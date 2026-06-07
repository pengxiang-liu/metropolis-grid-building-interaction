# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script conducts the sensitivity analysis for occupant behavior.
"""

import os
import configparser
import argparse
import shutil
import yaml
import copy
import pandas as pd
import openpyxl as px
import numpy as np

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# analyze the uncertainty of occupancy
def analyze_occupancy(config, args):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_csv = os.path.join(fp_std, "use_type.csv")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_dir, "evaluation", "occupant")
    fp_ins = os.path.join(fp_dmp, "instance")
    fp_wsp = os.path.join(fp_dmp, "workspace")
    fp_res = os.path.join(fp_dmp, "results")
    fp_out = os.path.join(fp_res, "occupancy.csv")
    for f in [fp_ins, fp_wsp, fp_res]:
        if not os.path.exists(f):
            os.makedirs(f)

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
    # load the standard use type data
    df_csv = pd.read_csv(fp_csv, dtype = str)
    use_types = sorted(list(set(df_csv[city].values)))
    if "unknown" in use_types:
        use_types.remove("unknown")
    # set other parameters
    targets = ["occupancy rate", "home appliances", "artificial lighting",
               "IT equipment"]
    factors = [0.8, 1.0, 1.2]
    
    # create corresponding scenarios
    yaml_files = []
    for ut in tqdm(["residential", "mercantile"]):
        assert ut in use_types, f"Use type {ut} not found in {fp_csv}."
        for target in targets:
            for factor in factors:
                for mode in preferences:
                    yaml_files.append(create_scenario(
                        ut, target, factor, mode, fp_ins, fp_wsp, fp_arc, fp_epw
                    ))
    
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
    
    # export the results
    print("Exporting the results ...")
    columns = [
        "GRID_a_MWhyr", "GRID_l_MWhyr", "GRID_ve_MWhyr",
        "GRID_ww_MWhyr", "GRID_hs_MWhyr", "GRID_cs_MWhyr", 
        "GRID_pro_MWhyr",  "GRID_v_MWhyr", 
        "GRID_data_MWhyr", "GRID_cdata_MWhyr",
    ]
    for ut in tqdm(["residential", "mercantile"]):
        data = np.zeros((len(targets), len(factors)))
        for i, target in enumerate(targets):
            for j, factor in enumerate(factors):
                demand = []
                for mode in preferences:
                    fp = os.path.join(
                        fp_wsp, f"{ut} - {target}", f"F{factor}", mode,
                        "outputs", "data", "demand", "Total_demand.csv"
                    )
                    df = pd.read_csv(fp)
                    ld = 0
                    for c in columns:
                        ld += df[c].values[0]
                    demand.append(ld)
                data[i, j] = (demand[2] - demand[1]) / 2 / demand[0]
        col = [f"F{factor}" for factor in factors]
        ind = targets
        df = pd.DataFrame(data, columns = col, index = ind)
        df.to_csv(os.path.join(fp_res, f"{ut}.csv"))


# ----------------------------------------------------------------------- #
# create a scenario
def create_scenario(ut, target, factor, mode, fp_ins, fp_wsp, fp_arc, fp_epw):

    # set the path
    fp_exp = os.path.join(fp_wsp, f"{ut} - {target}", f"F{factor}", mode)
    fp_yml = os.path.join(fp_exp, "workflow.yml")
    fp_prj = os.path.abspath(os.path.join(fp_yml, "..", ".."))
    fp_scn = os.path.abspath(os.path.join(fp_yml, ".."))
    fp_geo = os.path.abspath(os.path.join(fp_scn, "geodata"))
    fp_dbs = os.path.abspath(os.path.join(fp_geo, "databases"))

    # copy the template instance
    if os.path.exists(fp_exp):
        shutil.rmtree(fp_exp)
    os.makedirs(fp_exp)
    for i in ["workflow.yml"]:
        fp_src = os.path.join(fp_ins, i)
        fp_dst = os.path.join(fp_exp, i)
        shutil.copyfile(fp_src, fp_dst)
    for i in ["geodata", "inputs"]:
        fp_src = os.path.join(fp_ins, i)
        fp_dst = os.path.join(fp_exp, i)
        shutil.copytree(fp_src, fp_dst, copy_function = shutil.copyfile)
    for i in ["solar-radiation", "thermal-network"]:
        fp_src = os.path.join(fp_ins, "outputs", "data", i)
        fp_dst = os.path.join(fp_exp, "outputs", "data", i)
        shutil.copytree(fp_src, fp_dst, copy_function = shutil.copyfile)
    shutil.copytree(os.path.join(fp_arc, mode), fp_dbs)
    
    # modify the use-type parameter
    fp_typ = os.path.join(fp_geo, "typology", "typology.csv")
    df_typ = pd.read_csv(fp_typ)
    df_typ.loc[0, "1ST_USE"] = ut.upper()
    df_typ.to_csv(fp_typ, index = False)
    # modify the occupancy parameter
    fp_use = os.path.join(fp_dbs, "archetypes", "use_types",
                          "USE_TYPE_PROPERTIES.xlsx")
    wb = px.load_workbook(fp_use)
    ws = wb["INTERNAL_LOADS"]
    error = 1
    for row in ws.iter_rows(min_row = 2):
        if row[0].value == ut.upper():
            match target:
                case "occupancy rate":
                    row[1].value = row[1].value * factor
                    error = 0
                case "home appliances":
                    row[4].value = row[4].value * factor
                    error = 0
                case "artificial lighting":
                    row[5].value = row[5].value * factor
                    error = 0
                case "IT equipment":
                    row[7].value = row[7].value * factor
                    error = 0
                case _:
                    raise ValueError(f"Target {target} not supported.")
    if error == 1:
        raise ValueError(f"Use type {ut} not found in {fp_use}.")
    wb.save(fp_use)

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
    wf_tmp[4][p]["databases-path"] = fp_dbs
    # simplify
    wf_smp = []
    for i in [0, 1, 2, 4, 5, 7, 8]:
        wf_smp.append(wf_tmp[i])
    # write the modified workflow
    with open(fp_yml, "w") as f:
        yaml.dump(wf_smp, f, sort_keys = False)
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
    analyze_occupancy(config, args)