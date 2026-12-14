# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Rebuild the HKUST expert group using the 2023 ERA5 simulations."""

import os
import subprocess
import shutil
import json
import numpy as np
import pandas as pd

HKUST = {
    "uid": "OSM_R3174704", "ut": "institutional", "year": 1993,
    "floors_ag": 8, "floors_bg": 7, "ht": 24
}


# ----------------------------------------------------------------------- #
# recover the original expert order and replace the highest-weight building
def select_experts(config, args, result, fp_mub):

    from pipe.estimate.expertise.builder import (
        filter_buildings, locate_cluster_center
    )

    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_imm = os.path.join(fp_dir, "preparation", "imagery", "metadata.json")
    fp_par = os.path.join(fp_dir, "annotation", "parameter.json")
    ut, cy = result["ut"], result["cy"]
    key = str((ut, cy))
    args.num_experts = len(result["wt"])
    dataset = filter_buildings(config, args, keeping = 0.5)
    buildings = {
        uid: info for stage in dataset.values() for uid, info in stage.items()
        if info["use_type"] == ut and info["construction_year"] == cy
    }
    cluster = locate_cluster_center(config, args, buildings)[key]
    assert cluster["ind"] == result["expert_group"]
    i = int(np.argmax(result["wt"]))
    result["replaced"] = {"index": i, "uid": cluster["uid"][i]}
    cluster["uid"][i] = result["uid"]
    print(f"Expert {cluster['ind']} R{i}: {result['uid']} ({result['wt'][i]:.2%})")

    # keep the scales and CEA attributes for the selected buildings only
    with open(fp_imm, "r") as f:
        meta = json.load(f)
    with open(fp_par, "r") as f:
        parameters = json.load(f)
    scale = 1 / 5e3
    result["load_scale"] = scale
    cluster["building"] = {}
    for uid in dict.fromkeys(cluster["uid"]):
        if uid == "PT2":
            cluster["building"][uid] = {"ht": 18, "fov_scale": 60 * 60 * scale}
            continue
        fov = meta[uid]["fov_shape"].split("x")
        if uid == result["uid"]:
            attr = dict(HKUST)
        else:
            height = buildings[uid]["height"]
            year = parameters[uid]["construction_year"].split("(")[1]
            attr = {
                "year": int(year.rstrip(")")), "ht": height,
                "floors_ag": int(height / 3), "floors_bg": int(height / 50)
            }
        attr["fov_scale"] = float(np.prod(fov, dtype = float) * scale)
        cluster["building"][uid] = attr
    result["fov_scale"] = cluster["building"][result["uid"]]["fov_scale"]

    with open(os.path.join(fp_mub, "reference.json"), "w") as f:
        json.dump({key: cluster}, f, indent = 4)
    with open(os.path.join(fp_mub, "inference.json"), "w") as f:
        json.dump(result, f, indent = 4)
    return cluster


# ----------------------------------------------------------------------- #
# convert the local ERA5 weather for CEA
def prepare_era5_weather(config, city, fp_cea):

    from utility.epw import ensure_era5_supplement, write_era5_epw

    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_wea = os.path.join(fp_dir, "collection", "weather", "era5")
    fp_era = os.path.join(fp_wea, f"{city}_2023.csv")
    fp_aux = os.path.join(fp_cea, f"{city}_2023_epw.csv")
    fp_epw = os.path.join(fp_cea, f"{city}_2023.epw")
    fp_key = os.path.join(config.get("path", "res"), "private", "portal.json")
    ensure_era5_supplement(fp_era, fp_aux, fp_key)
    write_era5_epw(fp_era, fp_aux, fp_epw, 2023)


# ----------------------------------------------------------------------- #
# simulate each distinct building once and export the typical expert curves
def rebuild_experts(config, args, fp_wsp, result):

    fp_cea = os.path.join(fp_wsp, "cea")
    fp_mub = os.path.join(fp_wsp, "mubex")
    for f in [fp_cea, fp_mub]:
        os.makedirs(f, exist_ok = True)
    cluster = select_experts(config, args, result, fp_mub)
    prepare_era5_weather(config, args.city, fp_cea)

    # run all scenarios in one QGIS session
    fp_script = os.path.join(os.path.dirname(__file__), "util_simulate.py")
    subprocess.run([config.get("exec", "qgis"), fp_script,
                    "--city", args.city], check = True)

    curves = np.empty((len(cluster["uid"]), 2, 8760), dtype = np.float32)
    for i, uid in enumerate(cluster["uid"]):
        fp_scn = os.path.join(fp_cea, f"R{i}")
        first = cluster["uid"].index(uid)
        if first != i:
            fp_src = os.path.join(fp_cea, f"R{first}")
            for folder in ["inputs", "outputs"]:
                shutil.copytree(os.path.join(fp_src, folder),
                                os.path.join(fp_scn, folder), dirs_exist_ok = True)
            curves[i] = curves[first]
            continue

        attr = cluster["building"][uid]
        fp_csv = os.path.join(fp_scn, "outputs", "data", "analysis", "typical",
                              "correction", "corr_final_energy.csv")
        curves[i] = load_expert_curve(fp_csv, uid, attr)

    expert = {"grid": curves[:, 0], "fuel": curves[:, 1]}
    fp_npz = os.path.join(fp_mub, f"expert_{cluster['ind']}.npz")
    np.savez(fp_npz, typical = expert)
    return expert["grid"]


# ----------------------------------------------------------------------- #
# match the normalization of the MUBEX training library
def load_expert_curve(fp_csv, uid, attr):

    from pipe.estimate.expertise.builder import ENERGY_COLUMNS

    df = pd.read_csv(fp_csv, parse_dates = ["date"], index_col = "date")
    hours = pd.date_range("2023-01-01", periods = 8760, freq = "h")
    fuels = ENERGY_COLUMNS["FUEL"]
    fuel = df.reindex(columns = [k + "_kWh" for k in fuels], fill_value = 0)
    load = np.array([df["GRID_kWh"], fuel.sum(axis = 1)])
    if not df.index.equals(hours) or not np.isfinite(load).all():
        raise ValueError(f"Invalid hourly CEA output: {fp_csv}")
    scaled = load * (load > 1e-2) / attr["fov_scale"]
    if uid != "PT2":
        scaled = scaled.round(4)
    return scaled / attr["ht"]
