# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Synchronize local and cloud files/folders using compressed SSH streams.
"""

import os
import configparser
import argparse
import subprocess
import shutil
import pathlib
import shlex
import json
import time
import stat
import gzip
import zlib

from datetime import datetime
from itertools import zip_longest
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    data_dir = config.get("path", "data")
    name_prj = pathlib.Path(data_dir).absolute().parent.name

    cloud_ip = list(get_cloud_ip(config).items())
    half = len(cloud_ip) // 2
    cloud_ip = [item for pair in zip_longest(cloud_ip[:half], cloud_ip[half:])
                for item in pair if item is not None]

    # process each city
    for city, ip_address in cloud_ip:
        if args.city is not None and args.city != city:
            continue
        print("-" * 80)
        print("Processing: {}...".format(city))
        # set the path
        username = ip_address.split("@", 1)[0]
        fp_loc = os.path.join(data_dir, city)
        fp_cld = f"/home/{username}/github/{name_prj}/data/{city}"
        # synchronize the data
        for path in args.path:
            path = pathlib.Path(path).as_posix()
            sync(ip_address, fp_loc, fp_cld, path, args.operation)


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
# sync the files or folders
def sync(ip_address, fp_loc, fp_cld, path, operation = "pull"):

    # check if the local folder exists
    print("Syncing path: {}...".format(path))
    fp_loc_full = os.path.dirname(os.path.abspath(os.path.join(fp_loc, path)))
    fp_cld_full = pathlib.PurePosixPath(fp_cld, path)
    if operation == "pull" and not os.path.exists(fp_loc_full):
        os.makedirs(fp_loc_full)
    # retry the synchronization up to 5 times
    for attempt in range(6):
        try:
            if operation == "diff":
                diff_data(ip_address, fp_loc_full, fp_cld_full, path)
            if operation == "push":
                push_data(ip_address, fp_loc_full, fp_cld_full, path)
            if operation == "pull":
                pull_data(ip_address, fp_loc_full, fp_cld_full, path)
            return
        except (subprocess.SubprocessError, OSError, EOFError, zlib.error) as e:
            if attempt == 5:
                raise
            print("Sync failed: {}. Retrying ({}/5) in 20 seconds...".format(
                e, attempt + 1
            ))
        time.sleep(20)


# ----------------------------------------------------------------------- #
# diff the data
def diff_data(ip_address, fp_loc_full, fp_cld_full, path):

    # get the local file sizes
    fp_cld_full = pathlib.PurePosixPath(fp_cld_full)
    fp_loc = pathlib.Path(fp_loc_full, fp_cld_full.name)
    sizes_loc = {}
    try:
        fp_loc.lstat()
        exists_loc = True
    except FileNotFoundError:
        exists_loc = False
    pending = [fp_loc] if exists_loc else []
    while pending:
        fp = pending.pop()
        info = fp.lstat()
        if stat.S_ISDIR(info.st_mode):
            pending.extend(fp.iterdir())
        elif stat.S_ISREG(info.st_mode):
            sizes_loc[fp.relative_to(fp_loc).as_posix()] = info.st_size

    # get the cloud file sizes using one SSH connection
    target = shlex.quote(str(fp_cld_full))
    cmd = [
        "ssh", "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=1", ip_address,
        f"if [ -e {target} ] || [ -L {target} ]; then "
        f"printf '1\\0'; find {target} -type f -printf '%p\\0%s\\0'; "
        f"else printf '0\\0'; fi"
    ]
    result = subprocess.run(cmd, stdout = subprocess.PIPE, check = True)
    records = result.stdout.split(b"\0")
    exists_cld = records[0] == b"1"
    sizes_cld = {}
    for i in range(1, len(records) - 1, 2):
        fp = pathlib.PurePosixPath(os.fsdecode(records[i]))
        sizes_cld[fp.relative_to(fp_cld_full).as_posix()] = int(records[i + 1])

    # report missing targets when there are no files to compare
    if not sizes_loc and not sizes_cld:
        if not exists_loc:
            print("Missing local: {}".format(path))
        if not exists_cld:
            print("Missing cloud: {}".format(path))

    # compare the file sizes and report failed files
    for name in sorted(sizes_loc.keys() | sizes_cld.keys()):
        fp = pathlib.PurePosixPath(path, name).as_posix()
        if name not in sizes_loc:
            print("Missing local: {}".format(fp))
        elif name not in sizes_cld:
            print("Missing cloud: {}".format(fp))
        elif sizes_loc[name] != sizes_cld[name]:
            print("Mismatch: {} (local: {} bytes, cloud: {} bytes)".format(
                fp, sizes_loc[name], sizes_cld[name]
            ))

    # report successful verification
    if exists_loc and exists_cld and sizes_loc == sizes_cld:
        print("Diff passed: {} ({} files checked)".format(
            path, len(sizes_loc)
        ))


# ----------------------------------------------------------------------- #
# push the data
def push_data(ip_address, fp_loc_full, fp_cld_full, path):

    # get the size of the local archive
    fp_cld_full = pathlib.PurePosixPath(fp_cld_full)
    total = get_loc_size(pathlib.Path(fp_loc_full, fp_cld_full.name))
    # push the local folder using compressed SSH streams
    target = shlex.quote(str(fp_cld_full.parent))
    cmd = [
        "ssh", "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=1", ip_address,
        f"mkdir -p -- {target} && tar -xzf - -C {target}"
    ]
    cmd_loc = ["tar", "-cf", "-", "-b", "1", "-C", fp_loc_full,
               "--", fp_cld_full.name]
    process = archive = None
    try:
        process = subprocess.Popen(cmd, stdin = subprocess.PIPE)
        archive = subprocess.Popen(cmd_loc, stdout = subprocess.PIPE)
        with tqdm.wrapattr(
            archive.stdout, "read", desc = path, total = total
        ) as source, gzip.GzipFile(fileobj = process.stdin, mode = "wb") as stream:
            shutil.copyfileobj(source, stream, 64 * 1024)
        process.stdin.close()
        archive.stdout.close()
        if archive.wait() != 0:
            raise subprocess.CalledProcessError(archive.returncode, cmd_loc)
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)
    finally:
        close_process(archive)
        close_process(process)


# ----------------------------------------------------------------------- #
# pull the data
def pull_data(ip_address, fp_loc_full, fp_cld_full, path):

    # get the size of the cloud archive
    total = get_cld_size(ip_address, fp_cld_full)
    # pull the cloud folder using compressed SSH streams
    cmd = [
        "ssh", "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=1", ip_address,
        f"tar -czf - -C {shlex.quote(str(fp_cld_full.parent))} "
        f"-- {shlex.quote(fp_cld_full.name)}"
    ]
    cmd_loc = ["tar", "-xf", "-", "-C", fp_loc_full]
    process = extract = None
    try:
        process = subprocess.Popen(cmd, stdout = subprocess.PIPE)
        extract = subprocess.Popen(cmd_loc, stdin = subprocess.PIPE)
        with tqdm.wrapattr(
            extract.stdin, "write", desc = path, total = total
        ) as stream, gzip.GzipFile(fileobj = process.stdout) as source:
            shutil.copyfileobj(source, stream, 64 * 1024)
        extract.stdin.close()
        if extract.wait() != 0:
            raise subprocess.CalledProcessError(extract.returncode, cmd_loc)
        process.stdout.close()
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)
    finally:
        close_process(extract)
        close_process(process)


# ----------------------------------------------------------------------- #
# close the subprocess and its streams
def close_process(process):

    if process is None:
        return
    if process.poll() is None:
        process.kill()
    process.wait()
    for stream in (process.stdin, process.stdout):
        if stream is None:
            continue
        try:
            stream.close()
        except BrokenPipeError:
            pass


# ----------------------------------------------------------------------- #
# get the local archive size
def get_loc_size(folder_path):
    folder_path = pathlib.Path(folder_path)
    cmd = [
        "tar", "-cf", os.devnull, "--totals", "-b", "1",
        "-C", str(folder_path.parent), "--", folder_path.name
    ]
    result = subprocess.run(
        cmd, stderr = subprocess.PIPE, text = True, check = True,
        env = dict(os.environ, LC_ALL = "C")
    )
    return int(result.stderr.rsplit("Total bytes written: ", 1)[1].split()[0])


# ----------------------------------------------------------------------- #
# get the cloud archive size
def get_cld_size(ip_address, folder_path):
    folder_path = pathlib.PurePosixPath(folder_path)
    cmd = [
        "ssh", "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=1", ip_address,
        f"LC_ALL=C tar -cf /dev/null --totals "
        f"-C {shlex.quote(str(folder_path.parent))} "
        f"-- {shlex.quote(folder_path.name)}"
    ]
    result = subprocess.run(
        cmd, stderr = subprocess.PIPE, text = True, check = True
    )
    return int(result.stderr.rsplit("Total bytes written: ", 1)[1].split()[0])


# ----------------------------------------------------------------------- #
# get the local folder modification time
def get_loc_mtime(folder_path):
    # get the modification time of the local folder
    mtime = str(int(os.path.getmtime(folder_path)))
    mtime = datetime.fromtimestamp(int(mtime))
    return mtime


# ----------------------------------------------------------------------- #
# get the cloud folder modification time
def get_cld_mtime(ip_address, folder_path):
    # command to get the modification time of the cloud folder
    folder_path = pathlib.Path(folder_path).as_posix()
    cmd = ["ssh", ip_address, f"stat -c %y {shlex.quote(folder_path)}"]
    # execute the command and get the output
    result = subprocess.run(
        cmd, stdout = subprocess.PIPE, text = True, check = True
    )
    mtime = result.stdout.strip()
    mtime = mtime.split('.')[0]
    mtime = datetime.strptime(mtime, "%Y-%m-%d %H:%M:%S")
    return mtime


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # define the paths for synchronization
    path = [
        "optimization",
    ]

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = None,
                        help = "city name (None for all cities)")
    parser.add_argument("--path", nargs = "+", default = path,
                        help = "files or folders to synchronize")
    parser.add_argument("--operation", default = "pull",
                        choices = ["diff", "push", "pull"],
                        help = "file operation")
    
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
