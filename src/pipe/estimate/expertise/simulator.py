# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates selected experts using their existing CEA inputs.
"""

import os
import sys
import shutil

from zipfile import ZipFile


# ----------------------------------------------------------------------- #
# rerun a typical expert and copy results to repeated reference slots
def simulate_expert(config, args, ut, cy, uid, indices):

    # set the path
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_cea = os.path.join(fp_dir, "estimation", "expertise", "cea")
    fp_sim = os.path.join(fp_cea, f"{ut}_{cy}")
    fp_scn = os.path.join(fp_sim, f"R{indices[0]}")
    fp_thm = os.path.join("outputs", "data", "thermal")
    fp_csv = os.path.join("outputs", "data", "analysis", "typical",
                          "correction", "corr_final_energy.csv")
    building = "B00001" if uid == "PT2" else uid
    required = [
        fp_csv, 
        os.path.join(os.path.dirname(fp_csv), f"corr_{building}.csv"),
        os.path.join(fp_thm, building, "parameters.json"),
        os.path.join(fp_thm, building, "hourly.csv")
    ]

    # prepare inputs and run the workflow
    if not all(os.path.isfile(os.path.join(fp_scn, fp)) for fp in required):
        os.makedirs(fp_scn, exist_ok = True)
        prepare_expert_inputs(fp_dir, fp_scn, ut, cy, uid)
        run_expert_workflow(config, fp_scn)
    for i in indices[1:]:
        if all(os.path.isfile(os.path.join(fp_sim, f"R{i}", fp)) for fp in required):
            continue
        for folder in ["inputs", "outputs"]:
            fp_src = os.path.join(fp_scn, folder)
            fp_dst = os.path.join(fp_sim, f"R{i}", folder)
            shutil.copytree(fp_src, fp_dst, dirs_exist_ok = True)
    return fp_scn


# ----------------------------------------------------------------------- #
# reuse prototype folders or archived building inputs
def prepare_expert_inputs(fp_dir, fp_scn, ut, cy, uid):

    folders = (
        "inputs/", "outputs/data/solar-radiation/",
        "outputs/data/occupancy/"
    )
    if uid == "PT2":
        fp_pro = os.path.join(fp_dir, "preparation", "prototype", "PT2",
                              f"{ut}_{cy}", "typical")
        for folder in folders:
            fp_src = os.path.join(fp_pro, folder)
            fp_dst = os.path.join(fp_scn, folder)
            shutil.copytree(fp_src, fp_dst, dirs_exist_ok = True)
    else:
        fp_zip = os.path.join(fp_dir, "simulation", "typical", uid + ".zip")
        extract_expert_inputs(fp_zip, fp_scn, folders)


# ----------------------------------------------------------------------- #
# extract selected folders from an archived simulation
def extract_expert_inputs(fp_zip, fp_scn, folders):

    with ZipFile(fp_zip) as z:
        files = [name for name in z.namelist() if name.startswith(folders)]
        z.extractall(fp_scn, members = files)


# ----------------------------------------------------------------------- #
# run demand and final energy with detailed thermal exports
def run_expert_workflow(config, fp_scn):

    # import local module: ceaforge
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import ceaforge as cf
    from ceaforge.check import get_environment

    workflow = [{
        "config": "default", "general:project": os.path.dirname(fp_scn),
        "general:scenario-name": os.path.basename(fp_scn),
    }, {
        "script": "demand", "parameters": {
            "multiprocessing": False, "overheating-warning": False,
            "retain-technical-results": True,
        },
    }, {
        "script": "final-energy", "parameters": {"what-if-name": "typical"},
    }]
    fp_yml = os.path.join(fp_scn, "workflow.yml")
    fp_yml = cf.set_workflow(workflow, fp_yml)

    # isolate the CEA configuration for each scenario
    env = get_environment()
    key = "USERPROFILE" if os.name == "nt" else "HOME"
    env[key] = os.path.abspath(fp_scn)
    executable = config.get("exec", "cea4")
    cf.run_workflow(executable, fp_yml, env = env, export_thermal = True)
    cf.correct_final_energy(fp_scn, what_if_name = "typical")
