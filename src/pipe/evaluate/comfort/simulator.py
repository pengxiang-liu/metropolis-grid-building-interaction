# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates HVAC operation and exports electricity components.
"""

import os
import sys
import json
import hashlib
import shutil
import subprocess
import yaml
import numpy as np
import pandas as pd

from pathlib import Path


MODES = ["typical", "efficient", "excessive"]
COMPONENTS = [
    "other", "heating_primary", "cooling_primary",
    "heating_auxiliary", "cooling_auxiliary",
]
ELECTRIC = [
    "Ea", "El", "Edata", "Epro", "Ev", "Eve", "Eaux",
    "Eaux_hs", "Eaux_cs", "Eaux_ww", "Eaux_fw", "Ehs_lat_aux",
    "E_sys",
]
CSV_ROUNDING = .000501


# ----------------------------------------------------------------------- #
# simulate one operating mode and retain its verified annual components
def simulate_mode(config, job):

    # get the arguments
    use = job["use_type"]
    mode = job["mode"]
    executable = config.get("exec", "cea4")
    # set the paths
    fp_src = job["source"]
    fp_scn = job["workspace"]
    fp_sbx = job["root"]
    fp_mod = os.path.join(config.get("path", "src"), "module")
    fp_run = os.path.abspath(__file__)
    fp_aux = os.path.join(fp_scn, "outputs", "data", "demand",
                          "B00001_auxiliary.csv")
    fp_jsn = os.path.join(fp_scn, "verified.json")
    fp_tmp = fp_jsn + ".tmp"
    fp_out = os.path.join(fp_scn, "stdout.txt")
    fp_err = os.path.join(fp_scn, "stderr.txt")

    # reuse a completed simulation with matching inputs
    if fp_mod not in sys.path:
        sys.path.insert(0, fp_mod)
    from ceaforge.check import get_environment, get_python_command
    from ceaforge.correction import correct_final_energy
    env = get_environment()
    env["PYTHONIOENCODING"] = "utf-8"
    command = get_python_command(executable, env = env)
    fp_cea = find_cea_package(command, env)
    signature = source_signature(config, fp_src, fp_cea)
    if os.path.isfile(fp_jsn) and os.path.isfile(fp_aux):
        with open(fp_jsn, encoding = "utf-8") as f:
            cached = json.load(f)
        if (cached["signature"] == signature and
                cached["auxiliary_hash"] == file_hash(fp_aux)):
            print(f"Reusing {use}/{mode}", flush = True)
            return cached["result"]

    # run demand and final energy in the same workspace
    systems = read_systems(fp_src, mode)
    fp_yml = prepare_scenario(fp_src, fp_scn, fp_sbx)
    env = prepare_environment(command[0], fp_scn, env)
    command += [fp_run, "workflow", "--workflow", fp_yml]
    print(f"Simulating {use}/{mode}", flush = True)
    with (open(fp_out, "w", encoding = "utf-8") as stdout,
          open(fp_err, "w", encoding = "utf-8") as stderr):
        process = subprocess.run(
            command, env = env, stdout = stdout, stderr = stderr
        )
    if process.returncode:
        raise RuntimeError(f"CEA simulation failed. See {fp_err}")

    # summarize the mode and save its completion record
    correct_final_energy(fp_scn, mode)
    result = summarize_mode(fp_src, fp_scn, mode, systems)
    result.update(use_type = use, mode = mode)
    if source_signature(config, fp_src, fp_cea) != signature:
        raise ValueError(f"Source changed during simulation: {fp_src}")
    record = {
        "signature": signature, "auxiliary_hash": file_hash(fp_aux),
        "result": result,
    }
    with open(fp_tmp, "w", encoding = "utf-8") as f:
        json.dump(record, f, indent = 2, allow_nan = False)
    os.replace(fp_tmp, fp_jsn)
    return result


# ----------------------------------------------------------------------- #
# copy the original inputs without mapping or regenerating occupancy
def prepare_scenario(fp_src, fp_scn, fp_root):

    # set the paths
    fp_wsp = Path(fp_root, "workspace")
    fp_wsp.mkdir(parents = True, exist_ok = True)
    fp_dst = Path(fp_scn).resolve()
    fp_org = os.path.join(fp_src, "cea.config")
    fp_cfg = os.path.join(fp_scn, "cea.config")
    fp_yml = os.path.join(fp_scn, "workflow.yml")

    # clean the workspace and copy the original inputs
    # Directory identity handles alternate Windows spellings of the same drive.
    if not any(parent.is_dir() and parent.samefile(fp_wsp) for parent in fp_dst.parents):
        raise ValueError(f"Scenario outside workspace: {fp_dst}")
    if fp_dst.is_dir():
        shutil.rmtree(fp_dst)
    for name in ["inputs", "outputs/data/occupancy",
                 "outputs/data/solar-radiation"]:
        fp_inp = os.path.join(fp_src, name)
        fp_out = os.path.join(fp_scn, name)
        shutil.copytree(fp_inp, fp_out)
    shutil.copy2(fp_org, fp_cfg)

    # write the demand and final energy workflow
    workflow = [
        {"config": fp_cfg, "general:project": os.path.dirname(fp_scn),
         "general:scenario-name": os.path.basename(fp_scn)},
        {"script": "demand", "parameters": {
            "multiprocessing": False, "retain-technical-results": True,
            "overheating-warning": False,
        }},
        {"script": "final-energy", "parameters": {
            "what-if-name": os.path.basename(fp_scn),
        }},
    ]
    with open(fp_yml, "w", encoding = "utf-8") as f:
        yaml.safe_dump(workflow, f, sort_keys = False)
    return fp_yml


# ----------------------------------------------------------------------- #
# locate the installed package using the Python that will run CEA
def find_cea_package(command, env):

    probe = (
        "import sys\n"
        "if sys.path[:1] == ['']:\n"
        "    sys.path.pop(0)\n"
        "from importlib.util import find_spec\n"
        "from pathlib import Path\n"
        "spec = find_spec('cea')\n"
        "if spec is None or spec.origin is None:\n"
        "    raise ImportError('CEA package not found')\n"
        "print(Path(spec.origin).resolve().parent)\n"
    )
    try:
        result = subprocess.run(
            command + ["-c", probe], env = env, capture_output = True,
            encoding = "utf-8", errors = "replace", timeout = 30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Cannot locate CEA using {command[0]}. {error}") from error
    fp_cea = result.stdout.rstrip().rsplit("\n", 1)[-1]
    if result.returncode or not os.path.isdir(fp_cea):
        raise RuntimeError(f"Cannot locate CEA using {command[0]}. {result.stderr.strip()}")
    return fp_cea


# ----------------------------------------------------------------------- #
# isolate the CEA configuration, native libraries and writable caches
def prepare_environment(fp_py, fp_scn, env):

    # set the paths
    fp_env = os.path.dirname(fp_py)
    fp_win = os.environ.get("SystemRoot", "C:\\Windows")
    fp_lib = os.path.join(fp_env, "Library")
    fp_cch = os.path.join(fp_scn, "cache")

    # isolate configuration and writable caches
    env = dict(env)
    for key in ["GDAL_DRIVER_PATH", "PROJ_LIB"]:
        env.pop(key, None)
    env.update({
        "USERPROFILE": fp_scn, "PYTHONUNBUFFERED": "1",
        "CEAFORGE_COMFORT_CONFIG": os.path.abspath(os.path.join(fp_scn, "cea.config")),
        "CEAFORGE_CORRECT_LOSSES": "1",
        "CEAFORGE_MAX_LOSS_RATIO": "0.2", "CEAFORGE_EXPORT_THERMAL": "0",
    })
    for key, name in [("NUMBA_CACHE_DIR", "numba"),
                      ("MPLCONFIGDIR", "matplotlib"), ("TEMP", "temp"),
                      ("TMP", "temp"), ("TMPDIR", "temp")]:
        fp_dir = os.path.join(fp_cch, name)
        os.makedirs(fp_dir, exist_ok = True)
        env[key] = fp_dir
    if os.name == "nt":
        env["PATH"] = os.pathsep.join([
            os.path.join(fp_lib, "bin"),
            os.path.join(fp_env, "Scripts"), fp_env,
            os.path.join(fp_win, "System32"), fp_win,
        ])
        for key, name in [("GDAL_DATA", "gdal"), ("PROJ_DATA", "proj")]:
            env[key] = os.path.join(fp_lib, "share", name)
    return env


# ----------------------------------------------------------------------- #
# reconcile the rerun and summarize independently auditable components
def summarize_mode(fp_src, fp_scn, mode, systems):

    # set the paths
    fp_dmd = os.path.join("outputs", "data", "demand", "B00001.csv")
    fp_org = os.path.join(fp_src, fp_dmd)
    fp_rep = os.path.join(fp_scn, fp_dmd)
    fp_ana = os.path.join(fp_scn, "outputs", "data", "analysis", mode)
    fp_cor = os.path.join(fp_ana, "correction")
    fp_hrl = os.path.join(fp_cor, "corr_B00001.csv")
    fp_ann = os.path.join(fp_cor, "corr_final_energy_buildings.csv")
    fp_aux = os.path.join(fp_scn, "outputs", "data", "demand",
                          "B00001_auxiliary.csv")

    # record differences in demand from the historical run
    original = read_hourly(fp_org)
    repeated = read_hourly(fp_rep)
    columns = original.select_dtypes(include = "number").columns.intersection(
        repeated.select_dtypes(include = "number").columns
    )
    if not original.date.equals(repeated.date):
        raise ValueError("Rerun dates changed.")
    error = (original[columns] - repeated[columns]).abs().max().max()
    if not np.isfinite(error):
        raise ValueError(f"Cannot compare demand with {fp_org}")

    # reconcile corrected loads and electricity components
    df = read_hourly(fp_hrl)
    aux = read_hourly(fp_aux)
    if not df.date.equals(repeated.date):
        raise ValueError("Corrected GRID and demand dates do not align.")
    if read_systems(fp_scn, mode) != systems:
        raise ValueError("Rerun changed the prototype HVAC supply.")
    parts, tower = split_electricity(df, aux, systems)
    values = parts.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid component electricity.")
    annual = pd.read_csv(fp_ann).set_index("name").loc["B00001"]
    if not np.isfinite(annual.GFA_m2) or annual.GFA_m2 <= 0:
        raise ValueError("Invalid floor area.")
    difference = parts.sum().sum() / 1000 - annual.GRID_MWh
    grid_columns = sum(c.endswith("_GRID_kWh") for c in df)
    tolerance = (.0005 * len(df) * grid_columns + 5) / 1000
    check_equal(difference, 0, "Annual GRID mismatch.", tolerance)
    efficiencies = {
        name + "_efficiency": system["efficiency"] if system else None
        for name, system in systems.items()
    }
    return {
        **efficiencies, "GFA_m2": float(annual.GFA_m2),
        "systems": systems,
        "energy_MWh": (parts[COMPONENTS].sum() / 1000).to_dict(),
        "auxiliary_MWh": {
            c: float(aux[c].sum() / 1000)
            for c in aux if c.endswith("_kWh")
        },
        "cooling_tower_MWh": float(tower.sum() / 1000),
        "base_hash": profile_hash(parts.other),
        "date_hash": hashlib.sha256(
            "|".join(df.date.astype(str)).encode()
        ).hexdigest(),
        "max_rerun_error": float(error),
        "annual_grid_difference_MWh": float(difference),
        "source": fp_src,
    }


# ----------------------------------------------------------------------- #
# separate conditioning auxiliaries from fixed building electricity
def split_electricity(df, aux, systems):

    if not df.date.equals(aux.date):
        raise ValueError("Auxiliary and corrected GRID dates do not align.")
    cols = [c for c in aux if c.endswith("_kWh")]
    values = aux[cols].to_numpy()
    if not np.isfinite(values).all() or (values < -1e-10).any():
        raise ValueError("Invalid auxiliary electricity.")
    # sum full-precision auxiliary columns
    def total(names):
        return aux[[name + "_kWh" for name in names]].sum(axis = 1)

    check_equal(total(["Ea", "El", "Edata", "Epro", "Ev", "Eve",
                       "Eaux"]), aux.E_sys_kWh, "E_sys mismatch.")
    check_equal(total(["Eaux_hs", "Eaux_cs", "Eaux_ww", "Eaux_fw",
                       "Ehs_lat_aux"]), aux.Eaux_kWh, "Aux mismatch.")
    check_equal(total(["fan_outdoor", "fan_recirculation"]),
                aux.Eve_kWh, "Fan decomposition mismatch.")
    # CEA rounds demand and the correction rounds the EV-free result again.
    check_equal(aux.E_sys_kWh - aux.Ev_kWh, df.E_sys_GRID_kWh,
                "Corrected E_sys mismatch.", 2 * CSV_ROUNDING)
    for season, name in [("cooling_season", "fan_recirculation_kWh"),
                         ("heating_season", "Ehs_lat_aux_kWh")]:
        check_equal(aux.loc[~aux[season], name], 0,
                    f"Ambiguous equipment attribution: {name}")
    main = ["Qhs_sys_GRID_kWh", "Qcs_sys_GRID_kWh"]
    grid = [c for c in df if c.endswith("_GRID_kWh")]
    extra = [c for c in grid if c not in main + ["E_sys_GRID_kWh"]]
    base = total(["Ea", "El", "Edata", "Epro", "Eaux_fw",
                  "Eaux_ww", "fan_outdoor"])
    heating, _ = split_conversion(df, "Qhs", systems["heating"])
    cooling, tower = split_conversion(df, "Qcs", systems["cooling"])
    result = pd.DataFrame({
        "other": base + df[extra].sum(axis = 1),
        "heating_primary": heating,
        "cooling_primary": cooling,
        "heating_auxiliary": total(["Eaux_hs", "Ehs_lat_aux"]),
        "cooling_auxiliary": total(["Eaux_cs", "fan_recirculation"]) + tower,
    })
    for name, system in systems.items():
        if system is None:
            check_equal(result[name + "_auxiliary"], 0,
                        f"Auxiliary electricity for absent {name} equipment.")
    check_equal(result.sum(axis = 1), df[grid].sum(axis = 1),
                "Reclassified GRID mismatch.", 2 * CSV_ROUNDING)
    return result, tower


# ----------------------------------------------------------------------- #
# split the reported GRID conversion into equipment and cooling tower loads
def split_conversion(df, prefix, system):

    load = df[prefix + "_sys_kWh"]
    grid_col = prefix + "_sys_GRID_kWh"
    if system is None:
        check_equal(load, 0, f"Thermal load for absent {prefix} equipment.")
        check_equal(df.get(grid_col, 0), 0,
                    f"GRID load for absent {prefix} equipment.")
        zeros = pd.Series(0.0, index = df.index)
        return zeros, zeros

    efficiency = system["efficiency"]
    # CEA uses tower_power * (thermal load + compressor electricity).
    ratio = 1 + system["tower_power"] * (efficiency + 1)
    grid = df[grid_col]
    check_equal(load * (ratio / efficiency), grid,
                f"Load/efficiency mismatch for {prefix}.",
                CSV_ROUNDING * (1 + ratio / efficiency))
    primary = grid / ratio
    return primary, grid - primary


# ----------------------------------------------------------------------- #
# read the prototype's installed space heating and cooling equipment
def read_systems(workspace, mode):

    from ceaforge.correction import correction_inputs

    analysis, buildings, towers = correction_inputs(workspace, mode)
    supply = buildings["B00001"]
    result = {}
    for name in ["heating", "cooling"]:
        system = supply["space_" + name] or {}
        if not system or system.get("scale") == "NONE":
            result[name] = None
            continue
        if system.get("carrier") != "GRID" or system.get("scale") != "BUILDING":
            raise ValueError(
                f"Expected building-scale electric {name} in {analysis}"
            )
        secondary = system.get("secondary_component")
        tower = system.get("tertiary_component")
        # CEA's building final energy model has no separate HEX consumption.
        if secondary and not (name == "heating" and secondary.startswith("HEX")):
            raise ValueError(f"Unsupported secondary equipment in {analysis}")
        if tower and (name != "cooling" or tower not in towers):
            raise ValueError(f"Unsupported tertiary equipment in {analysis}")
        efficiency = float(system.get("efficiency") or 0)
        tower_power = float(towers[tower]) if tower else 0.0
        if not np.isfinite(efficiency) or efficiency <= 0:
            raise ValueError(f"Invalid {name} efficiency in {analysis}")
        if not np.isfinite(tower_power) or tower_power < 0:
            raise ValueError(f"Invalid cooling tower factor in {analysis}")
        result[name] = {
            "assembly_code": system.get("assembly_code"),
            "primary_component": system.get("primary_component"),
            "secondary_component": secondary, "tertiary_component": tower,
            "efficiency": efficiency, "tower_power": tower_power,
        }
    return result


# ----------------------------------------------------------------------- #
# read aligned hourly data and reject incomplete calendar years
def read_hourly(fp_csv):

    df = pd.read_csv(fp_csv)
    if len(df) != 8760 or "date" not in df:
        raise ValueError(f"Expected one complete 8760-hour year in {fp_csv}")
    df["date"] = pd.to_datetime(df.date)
    dates = pd.DatetimeIndex(df.date)
    if dates.hasnans:
        raise ValueError(f"Missing hourly timestamps in {fp_csv}")
    expected = pd.date_range(
        f"{dates[0].year}-01-01", f"{dates[0].year + 1}-01-01",
        freq = "h", inclusive = "left",
    )
    expected = expected[~((expected.month == 2) & (expected.day == 29))]
    if not dates.equals(expected):
        raise ValueError(f"Expected one complete CEA calendar year in {fp_csv}")
    return df


# ----------------------------------------------------------------------- #
# check numeric accounting identities using explicit rounding tolerances
def check_equal(left, right, message, tolerance = 1e-8):

    if not np.allclose(left, right, rtol = 0, atol = tolerance):
        raise ValueError(message)


# ----------------------------------------------------------------------- #
# fingerprint all source inputs, outputs and relevant runtime code
def source_signature(config, fp_src, fp_cea):

    # set the paths
    fp_mod = os.path.join(config.get("path", "src"), "module", "ceaforge")
    fp_cfg = os.path.join(fp_src, "cea.config")
    fp_run = os.path.abspath(__file__)

    # collect source files and runtime dependencies
    files = []
    for name in ["inputs", "outputs/data"]:
        fp_dir = os.path.join(fp_src, name)
        for fp_root, _, names in os.walk(fp_dir):
            files.extend(os.path.join(fp_root, name) for name in names)
    files.append(fp_cfg)
    files.extend(os.path.join(fp_mod, name) for name in [
        "runner.py", "correction.py",
    ])
    files.append(fp_run)
    for name in ["default.config", "demand/electrical_loads.py",
                 "demand/thermal_loads.py", "demand/demand_writers.py",
                 "analysis/final_energy/calculation.py", "analysis/final_energy/main.py",
                 "technologies/components.py", "technologies/cooling_tower.py",
                 "utilities/date.py"]:
        files.append(os.path.join(fp_cea, *name.split("/")))
    content = [(fp_file, file_hash(fp_file)) for fp_file in sorted(files)]
    text = json.dumps(content, sort_keys = True).encode()
    return hashlib.sha256(text).hexdigest()


# ----------------------------------------------------------------------- #
# hash files and numeric profiles for cache validation
def file_hash(fp_src):

    with open(fp_src, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ----------------------------------------------------------------------- #
# hash rounded hourly profiles
def profile_hash(values):

    values = np.round(np.asarray(values, dtype = float), 8)
    return hashlib.sha256(values.tobytes()).hexdigest()


# ----------------------------------------------------------------------- #
# run the external CEA CLI with existing corrections and an export hook
def run_export():

    # set the paths
    fp_src = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )))
    fp_mod = os.path.join(fp_src, "module", "ceaforge")

    # install the corrections and auxiliary export hook
    sys.path.insert(0, fp_mod)
    from cea import config as cea_config
    fp_cfg = os.environ.get("CEAFORGE_COMFORT_CONFIG")
    if fp_cfg:
        cea_config.CEA_CONFIG = fp_cfg
        initialize = cea_config.Configuration.__init__

        # The CEA API also constructs Configuration() with its import-time default.
        def initialize_config(self, config_file = fp_cfg):
            initialize(self, config_file)

        cea_config.Configuration.__init__ = initialize_config
    import runner  # install the same corrections as prototype simulations
    from cea.demand import thermal_loads
    from cea.interfaces.cli.cli import main
    original = thermal_loads.write_results

    def write_results(bpr, name, date, locator, tsd, debug, config):
        original(bpr, name, date, locator, tsd, debug, config)
        export_auxiliary(bpr, name, date, locator, tsd)

    thermal_loads.write_results = write_results
    main()


# ----------------------------------------------------------------------- #
# export full-precision CEA electrical and ventilation components
def export_auxiliary(bpr, name, date, locator, tsd):

    # set the paths
    fp_csv = os.path.join(locator.scenario, "outputs", "data", "demand",
                          name + "_auxiliary.csv")

    # collect electrical loads and ventilation components
    from cea.demand import control_heating_cooling_systems as control
    from cea.demand.electrical_loads import P_FAN
    from cea.utilities import physics
    data = {"date": date}
    for name_load in ELECTRIC:
        values = np.asarray(getattr(tsd.electrical_loads, name_load))
        if np.isinf(values).any():
            raise ValueError(f"Infinite electrical load: {name_load}")
        data[name_load + "_kWh"] = np.nan_to_num(values) / 1000
    vent = tsd.ventilation_mass_flows
    temperature = tsd.rc_model_temperatures
    for label, mass, temp in [
        ("outdoor", vent.m_ve_mech, temperature.theta_ve_mech),
        ("recirculation", vent.m_ve_rec, temperature.T_int),
    ]:
        fan = P_FAN * 3600 * mass / physics.calc_rho_air(temp)
        data["fan_" + label + "_kWh"] = np.nan_to_num(fan) / 1000
    for label, function in [
        ("heating", control.is_heating_season),
        ("cooling", control.is_cooling_season),
    ]:
        data[label + "_season"] = [
            function(t, bpr) for t in range(len(date))
        ]
    pd.DataFrame(data).to_csv(fp_csv, index = False, float_format = "%.12f")


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    run_export()
