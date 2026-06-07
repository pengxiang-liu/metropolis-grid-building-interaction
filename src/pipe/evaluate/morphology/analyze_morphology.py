# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script tests all possible building morphologies (use-type and 
construction-year combinations) for selected buildings.
"""

import os
import configparser
import argparse
import shutil
import yaml
import copy
import pandas as pd
import numpy as np

from tqdm import tqdm
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# analyze building morphology and its impact on energy performance
def analyze_morphology(config, args):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_dmp = os.path.join(fp_dir, "evaluation", "morphology")
    fp_ins = os.path.join(fp_dmp, "instance")
    fp_wsp = os.path.join(fp_dmp, "workspace")
    fp_res = os.path.join(fp_dmp, "results")
    fp_euf = os.path.join(fp_res, "energy_use_flexibility.csv")
    fp_eui = os.path.join(fp_res, "energy_use_intensity.csv")
    for f in [fp_ins, fp_wsp, fp_res]:
        if not os.path.exists(f):
            os.makedirs(f)
    # if os.path.exists(fp_euf) and os.path.exists(fp_eui):
    #     print("Results already exist. Exiting...")
    #     return
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)

    # get the categories for the tasks
    category = {}
    for x in ["use_type", "construction_year"]:
        fp = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp, dtype = str)
        category[x] = sorted(list(set(df[city].values)))
        if "unknown" in category[x]:
            category[x].remove("unknown")
    ut_keys = category["use_type"]
    cy_keys = category["construction_year"]
    
    # run experiment
    print("Creating experiment scenarios...")
    # create scenarios for the selected building
    yaml_files = []
    total = len(ut_keys) * len(cy_keys)
    for ut, cy in tqdm(product(ut_keys, cy_keys), total = total,
                        leave = False):
        for mode in preferences:
            fp_yml = create_scenarios(
                ut, cy, mode, fp_ins, fp_wsp, fp_arc, fp_epw
            )
            if fp_yml != None:
                yaml_files.append(fp_yml)
    
    # run the simulation for the created scenarios
    print("Running the experiment...")
    # run with retry mechanism until all tasks are completed
    while True:
        if max_workers == 1:
            for fp_yml in yaml_files:
                run_cea_workflow(config, fp_yml)
        else:
            with ProcessPoolExecutor(max_workers = max_workers) as e:
                f = [e.submit(run_cea_workflow, config, fp_yml) for fp_yml in yaml_files]
                for _ in tqdm(as_completed(f), total = len(f)):
                    pass
        done_files = []
        for fp_yml in yaml_files:
            fp_dmd = os.path.join(os.path.dirname(fp_yml), "outputs", "data",
                                  "demand", "Total_demand.csv")
            if os.path.exists(fp_dmd):
                done_files.append(fp_yml)
        yaml_files = [fp_yml for fp_yml in yaml_files if fp_yml not in done_files]
        if len(yaml_files) == 0:
            print("All tasks are completed!")
            break
    
    # retrieve the results
    column_grid = [
        "GRID_a_MWhyr", "GRID_l_MWhyr", "GRID_ve_MWhyr",
        "GRID_ww_MWhyr", "GRID_hs_MWhyr", "GRID_cs_MWhyr", 
        "GRID_pro_MWhyr",  "GRID_v_MWhyr", 
        "GRID_data_MWhyr", "GRID_cdata_MWhyr"
    ]
    column_fuel = [
        "NG_hs_MWhyr", "COAL_hs_MWhyr", "OIL_hs_MWhyr", "WOOD_hs_MWhyr", 
        "NG_ww_MWhyr", "COAL_ww_MWhyr", "OIL_ww_MWhyr", "WOOD_ww_MWhyr"
    ]
    res_euf = np.zeros((len(ut_keys), len(cy_keys)))
    res_eui = np.zeros((len(ut_keys), len(cy_keys)))
    total = len(ut_keys) * len(cy_keys)
    for ut, cy in tqdm(product(ut_keys, cy_keys), total = total,
                        leave = False):
        if cy == "STANDARD8":
            s = 0
        load, area = [], []
        for mode in preferences:
            fp = os.path.join(
                fp_wsp, f"{ut}_{cy}", mode, "outputs", "data", 
                "demand", "Total_demand.csv"
            )
            df = pd.read_csv(fp)
            ld_grid, ld_fuel = 0, 0
            for c in column_grid:
                ld_grid += df[c].values[0]
            for c in column_fuel:
                ld_fuel += df[c].values[0]
            load.append([ld_grid, ld_fuel])
            area.append(df["GFA_m2"].values[0])
        load, area = np.array(load), np.array(area)
        flx = np.abs(load[0, 0] - load[1, 0]) / load[0, 0]
        eui = (load[0, 0] + load[0, 1]) / area[0]
        res_euf[ut_keys.index(ut), cy_keys.index(cy)] = flx
        res_eui[ut_keys.index(ut), cy_keys.index(cy)] = eui
    
    # calculate the averages
    df_euf = pd.DataFrame(res_euf, index = ut_keys, columns = cy_keys)
    df_eui = pd.DataFrame(res_eui, index = ut_keys, columns = cy_keys)
    # save the results
    df_euf.to_csv(fp_euf)
    df_eui.to_csv(fp_eui)


# ----------------------------------------------------------------------- #
# create the experiment for a specific archetype
def create_scenarios(ut, cy, mode, fp_ins, fp_wsp, fp_arc, fp_epw):

    # set the path
    fp_ben = os.path.join(fp_ins)
    fp_exp = os.path.join(fp_wsp, f"{ut}_{cy}", mode)
    fp_yml = os.path.join(fp_exp, "workflow.yml")
    fp_prj = os.path.abspath(os.path.join(fp_yml, "..", ".."))
    fp_scn = os.path.abspath(os.path.join(fp_yml, ".."))
    fp_geo = os.path.abspath(os.path.join(fp_scn, "geodata"))

    # copy the benchmark simulation files
    if os.path.exists(fp_exp):
        fp_dmd = os.path.join(fp_exp, "outputs", "data", "demand")
        if os.path.exists(fp_dmd):
            print(f"Experiment '{ut}_{cy} ({mode})' already exists.")
            return None
        else:
            return fp_yml
    else:
        os.makedirs(fp_exp)
        for i in ["workflow.yml"]:
            fp_src = os.path.join(fp_ben, i)
            fp_dst = os.path.join(fp_exp, i)
            shutil.copyfile(fp_src, fp_dst)
        for i in ["geodata", "inputs"]:
            fp_src = os.path.join(fp_ben, i)
            fp_dst = os.path.join(fp_exp, i)
            shutil.copytree(fp_src, fp_dst, copy_function = shutil.copyfile)
        for i in ["solar-radiation", "thermal-network"]:
            fp_src = os.path.join(fp_ben, "outputs", "data", i)
            fp_dst = os.path.join(fp_exp, "outputs", "data", i)
            shutil.copytree(fp_src, fp_dst, copy_function = shutil.copyfile)

    # modify typology parameters
    fp_csv = os.path.join(fp_geo, "typology", "typology.csv")
    df_csv = pd.read_csv(fp_csv)
    df_csv.loc[0, "1ST_USE"] = ut.upper()
    df_csv.loc[0, "STANDARD"] = cy.upper()
    df_csv.to_csv(fp_csv, index = False)

    # load workflow
    with open(fp_yml, "r") as f:
        workflow = yaml.safe_load(f)
    # copy the workflow
    wf_tmp = copy.deepcopy(workflow)
    # modify general settings
    wf_tmp[0]["general:project"] = fp_prj
    wf_tmp[0]["general:scenario-name"] = os.path.basename(os.path.dirname(fp_yml))
    # modify parameters
    p = "parameters"
    wf_tmp[1][p]["input-file"] = os.path.join(fp_geo, "typology", "typology.csv")
    wf_tmp[1][p]["output-path"] = os.path.join(fp_geo, "typology")
    wf_tmp[2][p]["project"] = os.path.basename(fp_prj)
    wf_tmp[2][p]["scenario"] = os.path.basename(fp_scn)
    wf_tmp[2][p]["output-path"] = os.path.abspath(os.path.join(fp_prj, ".."))
    wf_tmp[2][p]["zone"] = os.path.join(fp_geo, "shapefile", "zone.shp")
    wf_tmp[2][p]["terrain"] = os.path.join(fp_geo, "terrain", "dem.tif")
    wf_tmp[2][p]["streets"] = os.path.join(fp_geo, "shapefile", "streets.shp")
    wf_tmp[2][p]["surroundings"] = os.path.join(fp_geo, "shapefile", "surroundings.shp")
    wf_tmp[2][p]["typology"] = os.path.join(fp_geo, "typology", "typology.dbf")
    wf_tmp[3][p]["weather"] = fp_epw
    wf_tmp[4][p]["databases-path"] = os.path.join(fp_arc, mode)
    # simplify
    wf_smp = []
    for i in [0, 1, 2, 4, 5, 7, 8]:
        wf_smp.append(wf_tmp[i])
    # write the modified workflow
    with open(fp_yml, "w") as f:
        yaml.dump(wf_smp, f, sort_keys = False, width = 1000)
    # return the path of the modified workflow
    return fp_yml


# ----------------------------------------------------------------------- #
# run the cea workflow
def run_cea_workflow(config, fp_yml):
    # set the path for output and error logs
    fp_out = os.path.join(os.path.dirname(fp_yml), "stdout.txt")
    fp_err = os.path.join(os.path.dirname(fp_yml), "stderr.txt")
    try:
        cmd = config.get("cea", "interpreter")
        cmd += ' workflow --workflow'
        cmd += ' {}'.format(fp_yml)
        cmd += ' >> "{}" 2>> "{}"'.format(fp_out, fp_err)
        os.system(cmd)
    except Exception as e:
        print(f"Error in task {fp_yml}: {e}")
    # check error
    error = 0
    assert os.path.exists(fp_err), "Error: {} not found!".format(fp_err)
    assert os.path.exists(fp_out), "Error: {} not found!".format(fp_out)
    # read the error file
    with open(fp_err, "r") as f:
        for line in f:
            for message in ["Error", "Exception"]:
                if message in line:
                    error += 1
    # read the output file
    with open(fp_out, "r") as f:
        lines = f.readlines()
        if not lines[-1].startswith("Execution time:"):
            error += 1
    # raise error if any
    if error > 0:
        raise RuntimeError(f"Error in task {fp_yml}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["baseline", "efficient", "wasteful"],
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
    analyze_morphology(config, args)