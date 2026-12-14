# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script analyzes the sensitivity of building envelope parameters on
energy performance.
"""

import os
import sys
import argparse
import configparser
import pandas as pd
import numpy as np

from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from simulator import (
    MODES, PARAMETERS, SOLAR, read_envelope, simulate_radiation,
    simulate_case, clean_scenario,
)


# ----------------------------------------------------------------------- #
# analyze envelope sensitivity
def eval_envelope(config, args):

    # get the arguments
    city = args.city
    prototype = args.prototype
    variation = args.variation
    num_workers = args.num_workers
    experiment = f"{prototype}_{variation:.2f}"
    # set the paths
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_mod = os.path.join(config.get("path", "src"), "module")
    fp_sbx = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "evaluation", "envelope", city, experiment)
    fp_dmp = os.path.join(fp_dir, "evaluation", "envelope")
    fp_bas = os.path.join(fp_dmp, "baseline.csv")
    fp_sen = os.path.join(fp_dmp, "sensitivity.csv")
    # create the result directory
    for f in [fp_sbx, fp_dmp]:
        os.makedirs(f, exist_ok = True)
    # assert that the variation is in (0, 1)
    assert 0 < variation < 1, "Variation must be in (0, 1)."

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    num_cpus = max(os.cpu_count() or 1, 1)
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(num_cpus / 2)), 0)
    else:
        max_workers = min(max(num_cpus - 1, 1), num_workers)

    # check CEA and prepare the tasks
    sys.path.insert(0, fp_mod)
    import ceaforge as cf
    cf.check_executable(config.get("exec", "cea4"))
    metadata, jobs, solar, _ = prepare_tasks(config, args, fp_sbx)
    print(
        f"{len(metadata)} archetypes; {len(jobs) * 3} demand runs; "
        f"{len(solar)} radiation runs (completed work is reused).",
        flush = True,
    )

    # simulate shared radiation and the operating modes
    run_tasks(
        simulate_radiation, config, solar, max(max_workers // 2, 1),
        "Radiation",
    )
    energy = dict(run_tasks(
        simulate_case, config, jobs, max_workers, "Demand (3 modes)"
    ))

    # remove shared work folders after all processes finish
    for name in ["demand", "radiation"]:
        fp_wsp = os.path.join(fp_sbx, "workspace", name)
        clean_scenario(fp_wsp, fp_sbx)

    # export the baseline and sensitivity tables
    df_bas, df_sen = summarize_results(metadata, energy, variation)
    df_bas.to_csv(fp_bas, index = False)
    df_sen.to_csv(fp_sen, index = False)
    print(
        f"Saved {len(df_bas)} baselines and {len(df_sen)} sensitivities "
        f"to {fp_dmp}", flush = True,
    )


# ----------------------------------------------------------------------- #
# prepare prototype metadata and simulation tasks
def prepare_tasks(config, args, fp_sbx):

    # get the arguments
    city = args.city
    prototype = args.prototype
    variation = args.variation
    # set the paths
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pro = os.path.join(fp_dir, "preparation", "prototype", prototype)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_csv = os.path.join(fp_std, "construction_year.csv")
    # get the construction periods
    types = ["residential", "business"]
    years = sorted(set(pd.read_csv(fp_csv)[city]) - {"unknown"})

    # read each prototype's construction and envelope
    metadata, jobs, solar = {}, [], []
    for ut, cy in product(types, years):
        ct = "RES" if ut == "residential" else "COM"
        ct += cy.removeprefix("S")
        fp_src = os.path.join(fp_pro, f"{ut}_{cy}")
        fp_dbs = os.path.join(fp_src, "typical", "inputs", "database")
        fp_con = os.path.join(fp_dbs, "ARCHETYPES", "CONSTRUCTION",
                              "CONSTRUCTION_TYPES.csv")
        construction = pd.read_csv(fp_con).set_index("const_type")
        base = read_envelope(fp_dbs, ct)
        meta = {
            "city": city, "prototype": prototype, "use_type": ut,
            "construction_year": cy, "const_type": ct,
            "year_start": int(construction.loc[ct, "year_start"]),
            "year_end": int(construction.loc[ct, "year_end"]), **base,
        }
        metadata[(ut, cy)] = meta

        # create baseline and perturbation tasks
        tasks = create_jobs(variation, meta, base, fp_src, fp_sbx)
        jobs.extend(tasks)
        solar.extend(job for job in tasks if job["parameter"] in SOLAR)

    # check the task set
    if not jobs:
        raise ValueError("No prototype combinations.")
    return metadata, jobs, solar, years


# ----------------------------------------------------------------------- #
# create baseline and single-parameter tasks
def create_jobs(variation, meta, base, fp_src, fp_sbx):

    # get the arguments
    ut = meta["use_type"]
    cy = meta["construction_year"]
    ct = meta["const_type"]
    # set the paths
    fp_wsp = os.path.join(fp_sbx, "workspace", "demand", f"{ut}_{cy}")
    fp_res = os.path.join(fp_sbx, "results", f"{ut}_{cy}")
    fp_log = os.path.join(fp_sbx, "logs", f"{ut}_{cy}")
    fp_org = os.path.join(fp_src, "typical", "outputs", "data",
                          "solar-radiation")
    fp_sol = os.path.join(fp_sbx, "workspace", "radiation", f"{ut}_{cy}")
    fp_cch = os.path.join(fp_sbx, "cache", "radiation", f"{ut}_{cy}")

    # set the baseline and perturbation factors
    cases = [("baseline", "baseline", 1.0)] + [
        (parameter, side, 1 + sign * variation)
        for parameter in PARAMETERS
        for side, sign in [("low", -1), ("high", 1)]
    ]

    # create each scenario
    jobs = []
    for parameter, side, factor in cases:
        case = "baseline" if parameter == "baseline" else f"{parameter}_{side}"
        fp_scn = os.path.join(fp_wsp, case)
        fp_jsn = os.path.join(fp_res, case + ".json")
        fp_out = os.path.join(fp_log, case)
        fp_sun = os.path.join(fp_sol, case)
        fp_rad = os.path.join(fp_cch, case) if parameter in SOLAR else fp_org

        values = base.copy()
        if parameter != "baseline":
            values[parameter] *= factor
            upper = 1 - base["F_F"] if parameter == "SHGC" else 1
            if parameter in SOLAR and not 0 < values[parameter] < upper:
                raise ValueError(
                    f"Unphysical perturbation: {ct}/{parameter}/{side}"
                )
        job = {
            "key": (ut, cy, parameter, side), "const_type": ct,
            "parameter": parameter, "factor": factor, "values": values,
            "root": fp_sbx, "source": fp_src,
            "workspace": fp_scn, "result": fp_jsn, "logs": fp_out,
            "radiation": fp_rad,
        }
        if parameter in SOLAR:
            job["solar_scenario"] = fp_sun
        jobs.append(job)
    return jobs


# ----------------------------------------------------------------------- #
# execute independent tasks and propagate failures
def run_tasks(function, config, jobs, workers, description):

    # run serial tasks when requested
    if not jobs:
        return []
    if workers == 1:
        return [
            function(config, job)
            for job in tqdm(jobs, desc = description)
        ]

    # execute the tasks in a process pool
    workers = min(workers, len(jobs))
    with ProcessPoolExecutor(max_workers = workers) as executor:
        futures = [executor.submit(function, config, job) for job in jobs]
        try:
            completed = tqdm(as_completed(futures), total = len(futures),
                             desc = description)
            return [future.result() for future in completed]
        except BaseException:
            for future in futures:
                future.cancel()
            print(
                f"{description} failed; pending tasks cancelled.",
                flush = True,
            )
            raise


# ----------------------------------------------------------------------- #
# collect baseline and sensitivity results
def summarize_results(metadata, energy, variation):

    # collect each prototype's baseline and perturbations
    baseline, sensitivity = [], []
    for (ut, cy), meta in metadata.items():
        reference = summarize_energy(
            energy[(ut, cy, "baseline", "baseline")]
        )
        baseline.append({**meta, **reference})
        for parameter, side in product(PARAMETERS, ["low", "high"]):
            result = summarize_energy(energy[(ut, cy, parameter, side)])
            row = summarize_sensitivity(
                meta, result, reference, parameter, side, variation
            )
            sensitivity.append(row)

    # collect the result tables
    df_bas = pd.DataFrame(baseline)
    df_sen = pd.DataFrame(sensitivity)
    return df_bas, df_sen


# ----------------------------------------------------------------------- #
# summarize annual energy and flexibility
def summarize_energy(energy):

    # get the annual energy and floor area
    area = energy["typical"]["GFA_m2"]
    grid = energy["typical"]["GRID_MWh"]
    excessive = energy["excessive"]["GRID_MWh"]
    efficient = energy["efficient"]["GRID_MWh"]
    flexibility = abs(excessive - efficient) / 2

    # calculate EUI in MWh/m2/year and dimensionless EUF
    result = {
        "GFA_m2": area,
        "EUI_MWh_m2_yr": energy["typical"]["TOTAL_MWh"] / area,
        "EUF": flexibility / grid if grid != 0 else np.nan,
        "flexibility_MWh": flexibility,
    }
    for mode in MODES:
        for carrier in ["GRID", "TOTAL"]:
            column = f"{carrier}_{mode}_MWh"
            result[column] = energy[mode][carrier + "_MWh"]
    return result


# ----------------------------------------------------------------------- #
# calculate one perturbation's signed changes
def summarize_sensitivity(meta, result, reference, parameter, side,
                          variation):

    # get the perturbation and identifying fields
    change = -variation if side == "low" else variation
    factor = 1 + change
    keys = [
        "city", "prototype", "use_type", "construction_year", "const_type"
    ]
    row = {key: meta[key] for key in keys}
    row.update({
        "parameter": parameter, "level": side,
        "base_value": meta[parameter], "value": meta[parameter] * factor,
        "parameter_change_pct": change * 100, **result,
    })

    # calculate absolute and relative changes
    for metric in ["EUI_MWh_m2_yr", "EUF", "flexibility_MWh"]:
        value, base = result[metric], reference[metric]
        row["baseline_" + metric] = base
        row["delta_" + metric] = value - base
        row[metric + "_change_pct"] = (
            (value / base - 1) * 100 if base != 0 else np.nan
        )
    row["EUF_change_pp"] = (result["EUF"] - reference["EUF"]) * 100

    # check that the floor area is unchanged
    if not np.isclose(
        result["GFA_m2"], reference["GFA_m2"], atol = 1e-6
    ):
        raise ValueError(
            f"Area changed: {meta['use_type']}/"
            f"{meta['construction_year']}/{parameter}/{side}"
        )
    return row


# ----------------------------------------------------------------------- #
# parse the options
def parse_option(config):

    # create the argument parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--prototype", type = str, default = "PT2",
                        help = "prototype name")
    parser.add_argument("--variation", type = float, default = 0.05,
                        help = "relative perturbation as a fraction (0.05 for +/-5%%)")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers")

    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # main function
    eval_envelope(config, args)
