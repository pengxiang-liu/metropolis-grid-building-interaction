# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script conducts the sensitivity analysis for building archetypes.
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
# analyze the sensitivity of HVAC cooling COP
def analyze_cooling_cop(config, args):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_sup = os.path.join(fp_arc, "baseline", "assemblies", "SUPPLY.xlsx")
    fp_sen = os.path.join(fp_dir, "evaluation", "envelope")
    fp_ins = os.path.join(fp_sen, "instance")
    fp_dmp = os.path.join(fp_sen, "workspace", "cooling_cop")
    fp_res = os.path.join(fp_sen, "results")
    fp_out = os.path.join(fp_res, "cooling_cop.csv")
    for f in [fp_dmp, fp_res]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
    # load the standard archetype data
    df_sup = pd.read_excel(fp_sup, sheet_name = "COOLING")
    df_col = df_sup["efficiency"].values
    df_eff = df_col[df_col > 0]
    values = np.linspace(df_eff.min(), df_eff.max(), 10).round(2)

    # create corresponding scenarios
    yaml_files = []
    for idx, value in enumerate(tqdm(values)):
        for mode in preferences:
            yaml_files.append(create_scenario(
                fp_dmp, fp_ins, fp_arc, fp_epw, idx, value, mode
            ))
    # run with retry mechanism until all tasks are completed
    while True:
        # run the simulations
        if max_workers == 1:
            for fp_yml in tqdm(yaml_files, total = len(yaml_files)):
                run_cea_workflow(config, fp_yml)
        else:
            with ProcessPoolExecutor(max_workers = max_workers) as e:
                f = [e.submit(run_cea_workflow, config, fp_yml) 
                    for fp_yml in yaml_files]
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
    
    # columns for heating and cooling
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
    
    # export the results
    data = np.zeros((len(values), len(preferences)))
    for idx, value in enumerate(values):
        for mode in preferences:
            fp = os.path.join(
                fp_dmp, f"scenario_{idx}", mode, "outputs", "data", 
                "demand", "Total_demand.csv"
            )
            df = pd.read_csv(fp, index_col = 0)
            ld = 0
            for c in column_grid + column_fuel:
                ld += df[c].values[0]
            ld = ld / df["GFA_m2"].values[0]
            data[idx, preferences.index(mode)] = ld
    df = pd.DataFrame(data, columns = preferences)
    df.insert(0, "cop", values)
    df.to_csv(fp_out, index = False)


# ----------------------------------------------------------------------- #
# create a scenario with the specified cooling COP
def create_scenario(fp_dmp, fp_ins, fp_arc, fp_epw, idx, value, mode):

    # set the path
    fp_exp = os.path.join(fp_dmp, f"scenario_{idx}", mode)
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
    
    # modify the archetype data
    fp_csv = os.path.join(fp_geo, "typology", "typology.csv")
    df_csv = pd.read_csv(fp_csv)
    standard = df_csv["STANDARD"].values[0]
    fp_std = os.path.join(fp_dbs, "archetypes", "CONSTRUCTION_STANDARD.xlsx")
    df_std = pd.read_excel(fp_std, sheet_name = "SUPPLY_ASSEMBLIES")
    code = df_std[df_std["STANDARD"] == standard]["type_cs"].values[0]
    # modify the parameter
    fp_env = os.path.join(fp_dbs, "assemblies", "SUPPLY.xlsx")
    wb = px.load_workbook(fp_env)
    ws = wb["COOLING"]
    error = 1
    for row in ws.iter_rows(min_row = 2):
        if row[1].value == code:
            row[8].value = value
            error = 0
            break
    if error == 1:
        raise ValueError(f"Code {code} not found in {fp_env}.")
    wb.save(fp_env)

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
    analyze_cooling_cop(config, args)