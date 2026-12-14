# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script generates prototypes for the project.
"""

import os
import sys
import configparser
import argparse
import shutil
import pandas as pd
import numpy as np

from tqdm import tqdm
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# generate prototypes for the project
def gen_prototype(config, args):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    num_cpus = max(os.cpu_count() or 1, 1)
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(num_cpus / 2)), 0)
    if num_workers >= 1:
        max_workers = min(max(num_cpus - 1, 1), num_workers)

    # get the categories for the tasks
    category = {}
    for x in ["use_type", "construction_year"]:
        fp_csv = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp_csv, dtype = str)
        category[x] = sorted(list(set(df[city].values)))
        if "unknown" in category[x]:
            category[x].remove("unknown")
    ut_keys = category["use_type"]
    cy_keys = category["construction_year"]

    # set the name of the prototype buildings and the output filenames
    buildings = ["PT1", "PT2", "PT3"]
    filenames = ["B00001_radiation.csv", "B00001_geometry.csv",
                 "buidling_materials.csv"]
    
    # prepare radiation and scenario inputs
    prepare_radiation(config, args, buildings, ut_keys, cy_keys,
                      filenames, max_workers)
    prepare_scenarios(config, args, buildings, ut_keys, cy_keys,
                      filenames, max_workers)


# ----------------------------------------------------------------------- #
# prepare radiation for the prototypes
def prepare_radiation(config, args, buildings, ut_keys, cy_keys,
                      filenames, max_workers):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "preparation", "prototype", city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_con = os.path.join(fp_arc, "typical", "ARCHETYPES", "CONSTRUCTION",
                          "CONSTRUCTION_TYPES.csv")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # read the construction types and get the representative archetypes
    df_con = pd.read_csv(fp_con, dtype = str)
    archetypes = {}
    for ut, cy in product(ut_keys, cy_keys):
        ct = get_construction_type(ut, cy)
        assert ct in df_con["const_type"].values, f"Unknown type: {ct}"
        if ct not in archetypes:
            archetypes[ct] = (ut, cy)
    for ct in df_con["const_type"]:
        assert ct in archetypes, f"No representative type for {ct}"

    # set the tasks for preparing radiation
    tasks = list(product(buildings, df_con["const_type"]))

    # check the existence of the radiation results for the prototypes
    error = False
    for building, ct in tasks:
        fp_rad = os.path.join(fp_tmp, building, ct, "outputs", "data",
                              "solar-radiation")
        if not os.path.isdir(fp_rad):
            error = True
            break
    if not error:
        print("Prototype's radiation has already been prepared.")
        return
    
    # prepare radiation once for each building and construction type
    total = len(buildings) * len(df_con)
    if max_workers == 1:
        for building, ct in tqdm(tasks, total = total):
            prepare_radiation_task(config, args, building, ct, archetypes,
                                   filenames)
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as e:
            f = [e.submit(prepare_radiation_task, config, args, building, ct,
                          archetypes, filenames) for building, ct in tasks]
            for task in tqdm(as_completed(f), total = len(f)):
                task.result()


# ----------------------------------------------------------------------- #
# prepare radiation for a prototype
def prepare_radiation_task(config, args, building, ct, archetypes, filenames):

    # import local module: ceaforge
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import ceaforge as cf
    # get the arguments
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "preparation", "prototype", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_geo = os.path.join(fp_tmp, "geometry")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture", "typical")

    ut, cy = archetypes[ct]
    fp_scn = os.path.join(fp_tmp, building, ct)
    fp_yml = os.path.join(fp_scn, "workflow.yml")
    fp_rad = os.path.join(fp_scn, "outputs", "data", "solar-radiation")
    fp_flg = os.path.join(fp_scn, "radiation.done")
    files = [os.path.join(fp_rad, f) for f in filenames]
    if os.path.isdir(fp_rad):
        return
    # discard incomplete results before retrying
    for fp_del in files + [fp_flg]:
        if os.path.isfile(fp_del):
            os.remove(fp_del)
    fp_wsp = os.path.join(fp_geo, building, f"{ut}_{cy}", "typical")
    fp_tif = os.path.join(fp_geo, "topography", "terrain.tif")
    cea = prepare_inputs(config, fp_scn, fp_wsp, fp_arc, fp_tif, fp_epw)
    workflow = [
        x for x in cea.build_workflow()
        if x.get("script") in [None, "archetypes-mapper", "radiation"]
    ]
    cf.set_workflow(workflow, fp_yml)
    # isolate the CEA configuration for each temporary scenario
    env = os.environ.copy()
    env["USERPROFILE" if os.name == "nt" else "HOME"] = os.path.abspath(fp_scn)
    if os.name == "nt":
        # isolate CEA's Fiona / GDAL from the calling environment
        fp_exe = shutil.which(config.get("exec", "cea4")) or config.get("exec", "cea4")
        fp_cea = os.path.dirname(os.path.dirname(os.path.abspath(fp_exe)))
        fp_win = os.environ.get("SystemRoot", "C:\\Windows")
        env["PATH"] = os.pathsep.join([
            os.path.join(fp_cea, "Library", "bin"),
            os.path.join(fp_cea, "Scripts"), fp_cea,
            os.path.join(fp_win, "System32"), fp_win,
        ])
        env["GDAL_DATA"] = os.path.join(fp_cea, "Library", "share", "gdal")
        env["PROJ_DATA"] = os.path.join(fp_cea, "Library", "share", "proj")
        for key in ["GDAL_DRIVER_PATH", "PROJ_LIB"]:
            env.pop(key, None)
    cf.run_workflow(config.get("exec", "cea4"), fp_yml, env = env)
    if not all(os.path.isfile(fp_csv) and os.path.getsize(fp_csv) > 0
               for fp_csv in files):
        fp_out = os.path.join(fp_scn, "stdout.txt")
        raise RuntimeError(
            f"Missing radiation result in {fp_yml}; see {fp_out}"
        )
    with open(fp_flg, "w", encoding = "utf-8") as f:
        f.write("completed\n")


# ----------------------------------------------------------------------- #
# prepare scenario inputs for the prototypes
def prepare_scenarios(config, args, buildings, ut_keys, cy_keys,
                      filenames, max_workers):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the tasks
    tasks = list(product(buildings, ut_keys, cy_keys, preferences))

    # check the existence of the scenario inputs
    error = False
    for building, ut, cy, mode in tasks:
        fp_scn = os.path.join(
            config.get("path", "data"), city, "preparation",  "prototype", 
            building, f"{ut}_{cy}", mode
        )
        if not os.path.isdir(fp_scn):
            error = True
            break
    if not error:
        print("Prototype's scenario inputs have already been prepared.")
        return

    # create the scenario inputs for the prototype
    total = len(buildings) * len(ut_keys) * len(cy_keys) * len(preferences)
    if max_workers == 1:
        for building, ut, cy, mode in tqdm(tasks, total = total):
            prepare_scenario_task(config, args, building, ut, cy, mode,
                                  filenames)
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as e:
            f = [e.submit(prepare_scenario_task, config, args, building, ut,
                          cy, mode, filenames)
                 for building, ut, cy, mode in tasks]
            for task in tqdm(as_completed(f), total = len(f)):
                task.result()


# ----------------------------------------------------------------------- #
# prepare scenario inputs for a prototype
def prepare_scenario_task(config, args, building, ut, cy, mode, filenames):

    # import local module: ceaforge
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import ceaforge as cf
    # get the arguments
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "preparation", "prototype", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_geo = os.path.join(fp_tmp, "geometry")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture", mode)
    fp_pro = os.path.join(fp_dir, "preparation", "prototype")
    fp_prj = os.path.join(fp_pro, building, f"{ut}_{cy}")
    fp_scn = os.path.join(fp_prj, mode)
    fp_yml = os.path.join(fp_scn, "workflow.yml")
    if os.path.isdir(fp_scn):
        return
    # copy the radiation results for the same construction type
    ct = get_construction_type(ut, cy)
    fp_bct = os.path.join(fp_tmp, building, ct)
    fp_src = os.path.join(fp_bct, "outputs", "data", "solar-radiation")
    fp_dst = os.path.join(fp_scn, "outputs", "data", "solar-radiation")
    if not os.path.exists(fp_dst):
        os.makedirs(fp_dst)
    for n in filenames:
        shutil.copyfile(os.path.join(fp_src, n), os.path.join(fp_dst, n))
    # prepare CEA inputs and workflow
    fp_wsp = os.path.join(fp_geo, building, f"{ut}_{cy}", mode)
    fp_tif = os.path.join(fp_geo, "topography", "terrain.tif")
    cea = prepare_inputs(config, fp_scn, fp_wsp, fp_arc, fp_tif, fp_epw)
    workflow = cea.build_workflow()
    workflow = [x for x in workflow if x.get("script") != "radiation"]
    cf.set_workflow(workflow, fp_yml)


# ----------------------------------------------------------------------- #
# prepare CEA inputs for a prototype
def prepare_inputs(config, fp_scn, fp_wsp, fp_arc, fp_tif, fp_epw):

    # import local module: ceaforge
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import ceaforge as cf
    # set the path
    fp_zon = os.path.join(fp_wsp, "building-geometry", "zone.shp")
    fp_sur = os.path.join(fp_wsp, "building-geometry", "surroundings.shp")
    fp_str = os.path.join(fp_wsp, "networks", "streets.shp")
    for fp in [fp_zon, fp_sur, fp_str, fp_tif]:
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"{fp}; run exp_geodata.py first.")
    # prepare CEA inputs
    cea = cf.CEA4Wrapper(
        workspace = fp_scn,
        zone = fp_zon,
        surroundings = fp_sur,
        streets = fp_str,
        weather = fp_epw,
        terrain = fp_tif,
        database = fp_arc,
        executable = config.get("exec", "cea4"),
    )
    cea.prepare_inputs()
    return cea


# ----------------------------------------------------------------------- #
# get the construction type
def get_construction_type(ut, cy):
    return ("RES" if ut == "residential" else "COM") + cy.removeprefix("S")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["typical", "efficient", "excessive"],
                        help = "operating modes")
    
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
    gen_prototype(config, args)
