# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script provides common simulation and archive utilities.
"""

import os
import re
import shutil
import subprocess
import zlib

from zipfile import ZipFile, BadZipFile, ZIP_DEFLATED


# ----------------------------------------------------------------------- #
# run the script
def run(config, args, script, interp, mode, uid, **kwargs):
    fp_cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    match interp:
        case "default":
            interpreter = config.get("exec", "venv")
        case "qgis":
            interpreter = config.get("exec", "qgis")
        case _:
            raise ValueError("Invalid interpreter: {}".format(interp))
    cmd = [interpreter, os.path.join(fp_cwd, *script.split('/'))]
    cmd += ["--city", args.city, "--mode", mode, "--uid", uid]
    for key, value in kwargs.items():
        if isinstance(value, str):
            cmd += [f"--{key}", value]
        elif isinstance(value, bool):
            cmd += [f"--{key}"] if value else []
        elif isinstance(value, (int, float)):
            cmd += [f"--{key}", str(value)]
        else:
            raise ValueError(f"Invalid value: {value}")
    subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# check simulation completion, logs and optional typical inputs
def check_sim_error(fp_uid, mode, reuse = False, uid = None, checked = None):
    """Return 0 for complete results, or 1 for invalid results.
    uid defaults to the directory/archive name; supply it for temporary ZIPs.
    checked optionally stores unchanged ZIPs whose CRCs passed in this run.
    """
    fp_uid = os.fspath(fp_uid)
    if uid is None:
        uid = os.path.basename(os.path.normpath(fp_uid)).removesuffix(".zip")
    files = [
        "outputs/data/demand/Total_demand.csv",
        "outputs/data/demand/Total_demand_hourly.csv",
    ]
    fp_analysis = f"outputs/data/analysis/{mode}"
    for folder, name in [
        ("final-energy", "final_energy"),
        ("final-energy", "final_energy_buildings"),
        ("emissions", "emissions_buildings"),
        ("emissions", "emissions_operational"),
        ("emissions", "emissions_timeline"),
    ]:
        files += [
            f"{fp_analysis}/{folder}/{name}.csv",
            f"{fp_analysis}/correction/corr_{name}.csv",
        ]
    files.append(f"{fp_analysis}/correction/corr_{uid}.csv")
    if reuse:
        for folder, name in [
            ("building-geometry", "zone"),
            ("building-geometry", "surroundings"),
            ("networks", "streets"),
        ]:
            files += [f"inputs/{folder}/{name}.{ext}"
                      for ext in ["shp", "shx", "dbf", "prj"]]
        files += [
            "inputs/topography/terrain.tif",
            "inputs/weather/weather.epw",
            "inputs/database/ARCHETYPES/USE/USE_TYPES.csv",
            "inputs/database/ARCHETYPES/CONSTRUCTION/CONSTRUCTION_TYPES.csv",
            f"inputs/building-properties/schedules/{uid}.csv",
            f"outputs/data/solar-radiation/{uid}_radiation.csv",
            f"outputs/data/solar-radiation/{uid}_geometry.csv",
            "outputs/data/solar-radiation/buidling_materials.csv",
        ]
        files += [f"inputs/building-properties/{name}.csv" for name in [
            "envelope", "hvac", "indoor_comfort", "internal_loads", "supply"
        ]]
    error = re.compile(
        r"\b(?:error|fatal)\b|Traceback \(most recent call last\)|"
        r"\b\w*(?:Error|Exception)\s*:", re.IGNORECASE
    )
    logs = ["stdout.txt", "stderr.txt"]
    try:
        if fp_uid.endswith(".zip"):
            stat = os.stat(fp_uid)
            key = (os.path.abspath(fp_uid), stat.st_size, stat.st_mtime_ns,
                   stat.st_ctime_ns, stat.st_ino)
            with ZipFile(fp_uid, "r") as z:
                if not all(z.getinfo(f).file_size > 0 for f in files):
                    return 1
                for name in logs:
                    if error.search(z.read(name).decode("utf-8", errors = "replace")):
                        return 1
                if checked is None or key not in checked:
                    if z.testzip() is not None:
                        return 1
                    if checked is not None:
                        checked.add(key)
                return 0
        if not all(os.path.isfile(os.path.join(fp_uid, f)) and
                   os.path.getsize(os.path.join(fp_uid, f)) > 0 for f in files):
            return 1
        for name in logs:
            with open(os.path.join(fp_uid, name), encoding = "utf-8",
                      errors = "replace") as f:
                if any(error.search(line) for line in f):
                    return 1
    except (OSError, BadZipFile, KeyError, RuntimeError, EOFError,
            NotImplementedError, zlib.error):
        return 1
    return 0


# ----------------------------------------------------------------------- #
# archive all completed modes before removing working directories
def archive_uid(fp_dst, preferences, uid, checked = None):
    archives = []
    try:
        for mode in preferences:
            fp_uid = os.path.join(fp_dst, mode, uid)
            reuse = mode == "typical" and len(preferences) > 1
            if check_sim_error(fp_uid + ".zip", mode, reuse, uid = uid,
                               checked = checked) == 0:
                continue
            if check_sim_error(fp_uid, mode, reuse, uid = uid):
                raise RuntimeError(f"Invalid simulation results: {fp_uid}")
            fp_tmp = fp_uid + ".tmp.zip"
            archives.append((fp_tmp, fp_uid + ".zip"))
            # Omit reused radiation without changing the working directory.
            with ZipFile(fp_tmp, "w", compression = ZIP_DEFLATED,
                         compresslevel = 1) as z:
                for root, dirs, files in os.walk(fp_uid):
                    if (mode != "typical" and root == os.path.join(
                        fp_uid, "outputs", "data"
                    ) and "solar-radiation" in dirs):
                        dirs.remove("solar-radiation")
                    if root != fp_uid:
                        z.write(root, os.path.relpath(root, fp_uid))
                    for name in files:
                        fp = os.path.join(root, name)
                        z.write(fp, os.path.relpath(fp, fp_uid))
            if check_sim_error(fp_tmp, mode, reuse, uid = uid):
                raise RuntimeError(f"Invalid simulation archive: {fp_tmp}")
        for fp_tmp, fp_zip in archives:
            os.replace(fp_tmp, fp_zip)
    finally:
        for fp_tmp, _ in archives:
            if os.path.exists(fp_tmp):
                os.remove(fp_tmp)
    for mode in preferences:
        fp_uid = os.path.join(fp_dst, mode, uid)
        if os.path.isdir(fp_uid):
            shutil.rmtree(fp_uid)
