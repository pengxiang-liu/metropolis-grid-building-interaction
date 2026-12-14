# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates envelope scenarios and caches annual energy results.
"""

import os
import sys
import json
import time
import yaml
import shutil
import pandas as pd
import numpy as np

# envelope parameters and operating modes
MODES = ["typical", "efficient", "excessive"]
PARAMETERS = {
    "U-wall": ("WALL", "type_wall", "U_wall"),
    "U-roof": ("ROOF", "type_roof", "U_roof"),
    "U-win": ("WINDOW", "type_win", "U_win"),
    "SA-wall": ("WALL", "type_wall", "a_wall"),
    "SA-roof": ("ROOF", "type_roof", "a_roof"),
    "SHGC": ("WINDOW", "type_win", "G_win"),
    "WWR": (None, None, None),
    "ACH50": ("TIGHTNESS", "type_leak", "n50"),
}
SOLAR = ["SA-wall", "SA-roof", "SHGC", "WWR"]
RADIATION = [
    "B00001_radiation.csv", "B00001_geometry.csv",
    "buidling_materials.csv",
]


# ----------------------------------------------------------------------- #
# simulate the three operating modes
def simulate_case(config, job):

    # get the arguments
    key = job["key"]
    # set the paths
    fp_sbx = job["root"]
    fp_wsp = job["workspace"]
    fp_jsn = job["result"]

    # collect completed modes from the case summary
    records = load_result(fp_jsn) or {}
    for mode in MODES:
        fp_scn = os.path.join(fp_wsp, mode)
        if mode not in records:
            records[mode] = simulate_mode(config, job, mode)
            save_result(fp_jsn, records)
            clean_scenario(fp_scn, fp_sbx)

    # check that the operating modes share the same floor area
    energies = {mode: records[mode]["energy"] for mode in MODES}
    areas = [energies[mode]["GFA_m2"] for mode in MODES]
    if not np.allclose(
        areas, energies["typical"]["GFA_m2"], rtol = 0, atol = 1e-6
    ):
        raise ValueError(f"Area differs between operating modes: {fp_wsp}")
    clean_scenario(fp_wsp, fp_sbx)
    return key, energies


# ----------------------------------------------------------------------- #
# simulate one operating mode and archive its results
def simulate_mode(config, job, mode):

    # get the arguments
    executable = config.get("exec", "cea4")
    # set the paths
    fp_mod = os.path.join(config.get("path", "src"), "module")
    fp_scn = os.path.join(job["workspace"], mode)
    fp_src = job["radiation"]
    fp_log = job["logs"]
    fp_yml = os.path.join(fp_scn, "workflow.yml")
    fp_rad = os.path.join(fp_scn, "outputs", "data", "solar-radiation")

    # prepare and run the scenario
    sys.path.insert(0, fp_mod)
    import ceaforge as cf
    start = time.monotonic()
    workflow, env, values = prepare_scenario(config, job, mode, fp_scn)
    ignore = shutil.ignore_patterns("result.json")
    shutil.copytree(fp_src, fp_rad, ignore = ignore)
    check_radiation(fp_rad, values["WWR"])
    cf.set_workflow(workflow, fp_yml)
    cf.run_workflow(executable, fp_yml, env = env)
    cf.correct_final_energy(fp_scn)

    # archive the mode and collect its result
    energy = read_energy(fp_scn, mode)
    archive_logs(fp_scn, fp_log, mode)
    result = {
        "energy": energy, "parameters": values,
        "seconds": time.monotonic() - start,
    }
    return result


# ----------------------------------------------------------------------- #
# simulate shared radiation for a perturbed construction
def simulate_radiation(config, job):

    # get the arguments
    executable = config.get("exec", "cea4")

    # set the paths
    fp_mod = os.path.join(config.get("path", "src"), "module")
    fp_sbx = job["root"]
    fp_scn = job["solar_scenario"]
    fp_rad = job["radiation"]
    fp_log = job["logs"]
    fp_out = os.path.join(fp_scn, "outputs", "data", "solar-radiation")
    fp_flg = os.path.join(fp_rad, "result.json")
    fp_yml = os.path.join(fp_scn, "workflow.yml")

    # reuse completed radiation
    cached = load_result(fp_flg)
    if cached:
        check_radiation(fp_rad, job["values"]["WWR"])
        return cached

    # prepare and run the workflow
    sys.path.insert(0, fp_mod)
    import ceaforge as cf
    start = time.monotonic()
    workflow, env, values = prepare_scenario(
        config, job, "typical", fp_scn, True
    )
    cf.set_workflow(workflow, fp_yml)
    # CEA creates its own Daysim directory under TMPDIR. Keep the path short.
    if os.name == "posix":
        env["TMPDIR"] = "/tmp"
    cf.run_workflow(executable, fp_yml, env = env, correct_losses = False)
    check_radiation(fp_out, values["WWR"])

    # archive the radiation and logs before cleaning the scenario
    shutil.copytree(fp_out, fp_rad, dirs_exist_ok = True)
    archive_logs(fp_scn, fp_log, "radiation")
    result = {"seconds": time.monotonic() - start}
    save_result(fp_flg, result)
    clean_scenario(fp_scn, fp_sbx)
    return result


# ----------------------------------------------------------------------- #
# prepare the scenario inputs and workflow
def prepare_scenario(config, job, mode, fp_scn, radiation = False):

    # get the arguments
    ct = job["const_type"]
    parameter = job["parameter"]
    factor = job["factor"]

    # set the paths
    fp_sbx = job["root"]
    fp_src = os.path.join(job["source"], mode)
    fp_org = os.path.join(fp_src, "inputs")
    fp_inp = os.path.join(fp_scn, "inputs")
    fp_dbs = os.path.join(fp_inp, "database")
    clean_scenario(fp_scn, fp_sbx)
    os.makedirs(fp_scn, exist_ok = True)

    # copy the inputs and modify the envelope
    shutil.copytree(fp_org, fp_inp)
    values = modify_envelope(fp_dbs, ct, parameter, factor)

    # prepare the workflow and environment
    workflow = prepare_workflow(fp_src, fp_scn, mode, radiation)
    env = prepare_environment(config, fp_scn, fp_sbx)
    return workflow, env, values


# ----------------------------------------------------------------------- #
# prepare a demand or radiation workflow
def prepare_workflow(fp_src, fp_scn, mode, radiation):

    # set the paths
    fp_yml = os.path.join(fp_src, "workflow.yml")
    fp_prj = os.path.dirname(fp_scn)

    # select the workflow steps
    with open(fp_yml, encoding = "utf-8") as f:
        workflow = yaml.safe_load(f)
    workflow[0]["general:project"] = fp_prj
    workflow[0]["general:scenario-name"] = os.path.basename(fp_scn)
    scripts = ["archetypes-mapper", "radiation"] if radiation else [
        "archetypes-mapper", "occupancy", "demand", "final-energy"
    ]
    workflow = [x for x in workflow if x.get("script") in [None] + scripts]
    if radiation and not any(
        x.get("script") == "radiation" for x in workflow
    ):
        workflow.append({"script": "radiation", "parameters": {}})

    # configure deterministic single-process calculations
    for step in workflow[1:]:
        parameters = step.setdefault("parameters", {})
        script = step["script"]
        if script in ["radiation", "occupancy", "demand"]:
            parameters["multiprocessing"] = False
        if script == "radiation":
            parameters["write-sensor-data"] = False
        if script == "occupancy":
            parameters["occupancy-model"] = "deterministic"
        if script == "demand":
            parameters["use-dynamic-infiltration-calculation"] = False
            parameters["retain-technical-results"] = False
        if script == "final-energy":
            parameters["what-if-name"] = mode
    return workflow


# ----------------------------------------------------------------------- #
# isolate the scenario environment and caches
def prepare_environment(config, fp_scn, fp_sbx):

    # get the executable
    executable = config.get("exec", "cea4")

    # set the paths
    fp_cch = os.path.join(fp_sbx, "cache")
    fp_tmp = os.path.join(fp_scn, "temp")
    fp_num = os.path.join(fp_cch, "numba")
    fp_mpl = os.path.join(fp_cch, "matplotlib")
    os.makedirs(fp_tmp, exist_ok = True)

    # isolate configuration and writable caches
    env = os.environ.copy()
    env["USERPROFILE" if os.name == "nt" else "HOME"] = fp_scn
    env["NUMBA_CACHE_DIR"] = fp_num
    env["MPLCONFIGDIR"] = fp_mpl
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.update({key: fp_tmp for key in ["TEMP", "TMP", "TMPDIR"]})

    # isolate Windows GDAL and projection libraries
    if os.name == "nt":
        fp_exe = shutil.which(executable) or executable
        fp_cea = os.path.dirname(os.path.dirname(os.path.abspath(fp_exe)))
        fp_win = os.environ.get("SystemRoot", "C:\\Windows")
        fp_dir = os.path.join(fp_cea, "Library", "share")
        env["PATH"] = os.pathsep.join([
            os.path.join(fp_cea, "Library", "bin"),
            os.path.join(fp_cea, "Scripts"), fp_cea,
            os.path.join(fp_win, "System32"), fp_win,
        ])
        env["GDAL_DATA"] = os.path.join(fp_dir, "gdal")
        env["PROJ_DATA"] = os.path.join(fp_dir, "proj")
        for key in ["GDAL_DRIVER_PATH", "PROJ_LIB"]:
            env.pop(key, None)
    return env


# ----------------------------------------------------------------------- #
# read the effective envelope parameters
def read_envelope(fp_dbs, ct):

    # set the paths
    fp_con = os.path.join(fp_dbs, "ARCHETYPES", "CONSTRUCTION",
                          "CONSTRUCTION_TYPES.csv")
    fp_env = os.path.join(fp_dbs, "ASSEMBLIES", "ENVELOPE")

    # read the construction and assemblies
    construction = pd.read_csv(fp_con).set_index("const_type")
    row = construction.loc[ct]
    values = {}
    for parameter, (table, link, field) in PARAMETERS.items():
        if table is None:
            continue
        fp_csv = os.path.join(fp_env, f"ENVELOPE_{table}.csv")
        assembly = pd.read_csv(fp_csv, float_precision = "round_trip")
        assembly = assembly.set_index("code").loc[row[link]]
        values[parameter] = float(assembly[field])
        if parameter == "SHGC":
            values["G_win"] = float(assembly.G_win)
            values["F_F"] = float(assembly.F_F)
            values[parameter] *= 1 - values["F_F"]

    # check facade ratios and physical bounds
    columns = ["wwr_north", "wwr_south", "wwr_east", "wwr_west"]
    wwr = row[columns].astype(float)
    if not np.allclose(wwr, wwr.iloc[0], rtol = 0, atol = 1e-12):
        raise ValueError(f"A single WWR requires equal facade ratios: {ct}")
    values["WWR"] = float(wwr.iloc[0])
    for parameter in PARAMETERS:
        value = values[parameter]
        upper = 1 - values["F_F"] if parameter == "SHGC" else 1
        if (not np.isfinite(value) or value <= 0 or
                (parameter in SOLAR and value >= upper)):
            raise ValueError(f"Invalid {parameter} for {ct}: {value}")
    return values


# ----------------------------------------------------------------------- #
# modify one envelope parameter
def modify_envelope(fp_dbs, ct, parameter, factor):

    # set the paths
    fp_con = os.path.join(fp_dbs, "ARCHETYPES", "CONSTRUCTION",
                          "CONSTRUCTION_TYPES.csv")
    fp_env = os.path.join(fp_dbs, "ASSEMBLIES", "ENVELOPE")

    # get the baseline values
    before = read_envelope(fp_dbs, ct)
    if parameter == "baseline":
        return before
    table, link, field = PARAMETERS[parameter]
    fp_csv = os.path.join(fp_env, f"ENVELOPE_{table}.csv")
    value = before[parameter] * factor
    construction = pd.read_csv(fp_con, float_precision = "round_trip")
    selected = construction.const_type == ct

    # modify facade ratios or the selected assembly
    if parameter == "WWR":
        columns = ["wwr_north", "wwr_south", "wwr_east", "wwr_west"]
        construction.loc[selected, columns] *= factor
        construction.to_csv(fp_con, index = False)
    else:
        code = construction.loc[selected, link].item()
        df = pd.read_csv(fp_csv, float_precision = "round_trip")
        df[field] = df[field].astype(float)
        selected = df.code == code
        if selected.sum() != 1:
            raise ValueError(f"Ambiguous assembly {code}: {fp_csv}")
        df.loc[selected, field] = (
            value / (1 - before["F_F"]) if parameter == "SHGC" else value
        )
        if parameter.startswith("SA-"):
            df.loc[selected, field.replace("a_", "r_")] = 1 - value
        df.to_csv(fp_csv, index = False)

    # check the effective values after modification
    after = read_envelope(fp_dbs, ct)
    for key in PARAMETERS:
        expected = value if key == parameter else before[key]
        if not np.isclose(after[key], expected, rtol = 1e-12, atol = 1e-12):
            raise ValueError(f"Unexpected envelope change: {ct}/{key}")
    return after


# ----------------------------------------------------------------------- #
# read and verify corrected annual energy
def read_energy(fp_scn, mode):

    # set the paths
    fp_cor = os.path.join(fp_scn, "outputs", "data", "analysis", mode,
                          "correction")
    fp_ann = os.path.join(fp_cor, "corr_final_energy_buildings.csv")
    fp_hrl = os.path.join(fp_cor, "corr_final_energy.csv")

    # read the annual energy and floor area
    df = pd.read_csv(fp_ann)
    energy = df.set_index("name", verify_integrity = True).loc[
        "B00001", ["GRID_MWh", "TOTAL_MWh", "GFA_m2"]
    ].astype(float)
    if (not np.isfinite(energy).all() or (energy < 0).any() or
            energy.GFA_m2 <= 0):
        raise ValueError(f"Invalid annual energy / area: {fp_scn}")

    # reconcile hourly and annual energy
    hourly = pd.read_csv(fp_hrl)
    if (len(hourly) != 8760 or
            pd.to_datetime(hourly.date).duplicated().any()):
        raise ValueError(f"Incomplete hourly energy: {fp_scn}")
    for carrier in ["GRID", "TOTAL"]:
        total = hourly[carrier + "_kWh"].sum() / 1000
        if not np.isclose(
            total, energy[carrier + "_MWh"], atol = 0.01, rtol = 0
        ):
            raise ValueError(
                f"Annual / hourly energy mismatch: {fp_scn}/{carrier}"
            )
    return energy.to_dict()


# ----------------------------------------------------------------------- #
# check radiation files and effective window areas
def check_radiation(fp_rad, wwr):

    # set the paths
    fp_csv = os.path.join(fp_rad, "B00001_geometry.csv")
    files = [os.path.join(fp_rad, name) for name in RADIATION]

    # check the required files
    if not all(os.path.isfile(f) and os.path.getsize(f) > 0 for f in files):
        raise RuntimeError(f"Incomplete radiation: {fp_rad}")
    geometry = pd.read_csv(fp_csv)

    # check each facade's window ratio
    for direction in ["north", "south", "east", "west"]:
        facade = geometry[geometry.orientation == direction]
        window = facade.loc[facade.TYPE == "windows", "AREA_m2"].sum()
        wall = facade.loc[facade.TYPE == "walls", "AREA_m2"].sum()
        if not np.isclose(window / (window + wall), wwr, atol = 1e-6):
            raise ValueError(f"WWR / radiation mismatch: {direction}, {fp_rad}")


# ----------------------------------------------------------------------- #
# archive each mode's logs and configuration
def archive_logs(fp_scn, fp_log, mode):

    # set the paths
    names = ["stdout.txt", "stderr.txt", "workflow.yml", "cea.config"]
    files = [(os.path.join(fp_scn, name),
              os.path.join(fp_log, f"{mode}.{name}")) for name in names]

    # create the log directory
    os.makedirs(fp_log, exist_ok = True)

    # copy the logs before removing the scenario
    for fp_src, fp_dst in files:
        if os.path.isfile(fp_src):
            shutil.copy2(fp_src, fp_dst)


# ----------------------------------------------------------------------- #
# save an atomic completion record
def save_result(fp_jsn, result):

    # set the paths
    fp_dir = os.path.dirname(fp_jsn)
    fp_tmp = fp_jsn + ".tmp"
    os.makedirs(fp_dir, exist_ok = True)

    # replace the record after writing completes
    with open(fp_tmp, "w", encoding = "utf-8") as f:
        json.dump(result, f, indent = 2, allow_nan = False)
    os.replace(fp_tmp, fp_jsn)


# ----------------------------------------------------------------------- #
# read an existing completion record
def load_result(fp_jsn):

    # read the completed result
    if os.path.isfile(fp_jsn):
        with open(fp_jsn, encoding = "utf-8") as f:
            return json.load(f)
    return None


# ----------------------------------------------------------------------- #
# clean a scenario inside the workspace
def clean_scenario(fp_scn, fp_sbx):

    # resolve and check the paths
    fp_wsp = os.path.realpath(os.path.join(fp_sbx, "workspace"))
    fp_scn = os.path.realpath(fp_scn)
    if (os.path.commonpath([fp_wsp, fp_scn]) != fp_wsp or
            fp_scn == fp_wsp):
        raise ValueError(f"Scenario outside workspace: {fp_scn}")

    # remove the completed scenario
    if os.path.isdir(fp_scn):
        shutil.rmtree(fp_scn)
