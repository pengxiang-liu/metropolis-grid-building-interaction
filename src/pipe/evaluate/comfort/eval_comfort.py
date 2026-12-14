# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script evaluates HVAC configurations and conversion efficiencies.
"""

import os
import sys
import json
import tempfile
import argparse
import configparser
import numpy as np
import pandas as pd

from concurrent.futures import ProcessPoolExecutor
from simulator import MODES, COMPONENTS, simulate_mode


USES = ["residential", "business"]
SCENARIOS = {
    "no_hvac": (0, 0), "heating_only": (1, 0),
    "heating_cooling": (1, 1),
}


# ----------------------------------------------------------------------- #
# evaluate comfort sensitivity
def eval_comfort(config, args):

    # get the arguments
    city = args.city
    variation = args.variation
    num_workers = args.num_workers
    # set the paths
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "evaluation", "comfort")

    # prepare and simulate the operating modes
    if not 0 < variation < 1 or num_workers < 0:
        raise ValueError("Invalid variation or number of workers.")
    metadata, jobs = prepare_jobs(config, args)
    simulations = run_jobs(config, jobs, num_workers)
    df = summarize_results(metadata, simulations, variation)
    validate_results(df, city, args.prototype, variation)

    # save the baseline, sensitivities and auxiliary results
    os.makedirs(fp_dmp, exist_ok = True)
    baseline = df.parameter == "baseline"
    with tempfile.TemporaryDirectory(dir = fp_dmp) as staging:
        df.loc[baseline].to_csv(os.path.join(staging, "baseline.csv"), index = False)
        df.loc[~baseline].to_csv(os.path.join(staging, "sensitivity.csv"), index = False)
        with open(os.path.join(staging, "auxiliary.json"), "w", encoding = "utf-8") as f:
            json.dump(simulations, f, indent = 2, allow_nan = False)
        for name in ["baseline.csv", "sensitivity.csv", "auxiliary.json"]:
            os.replace(os.path.join(staging, name), os.path.join(fp_dmp, name))
    print(df.loc[baseline, ["use_type", "scenario", "EUF"]])
    print(f"{city} saved {baseline.sum()} baselines and "
          f"{(~baseline).sum()} sensitivities to {fp_dmp}")


# ----------------------------------------------------------------------- #
# run the requested city or every configured city
def run_cities(config, args, process_city):

    if args.city != "all":
        return process_city(config, args)

    fp_cities = os.path.join(config.get("path", "misc"), "cities.csv")
    cities = pd.read_csv(fp_cities).city_ascii
    if cities.empty or cities.isna().any() or not cities.is_unique:
        raise ValueError(f"Expected distinct city identifiers in {fp_cities}")
    failures = []
    for city in cities:
        print(f"Processing {city}", flush = True)
        try:
            city_args = argparse.Namespace(**(vars(args) | {"city": city}))
            process_city(config, city_args)
        except Exception as error:
            failures.append(city)
            print(f"{city} failed. {error}", file = sys.stderr, flush = True)
    if failures:
        raise SystemExit(f"Failed cities\n{', '.join(failures)}")


# ----------------------------------------------------------------------- #
# prepare six independent operating-mode simulations
def prepare_jobs(config, args):

    # get the arguments
    city = args.city
    prototype = args.prototype
    # set the paths
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pro = os.path.join(fp_dir, "preparation", "prototype", prototype)
    fp_sbx = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "evaluation", "comfort", city, prototype)

    # read construction metadata and prepare the mode workspaces
    metadata, jobs = {}, []
    for use in USES:
        fp_typ = os.path.join(fp_pro, f"{use}_S8")
        fp_dbs = os.path.join(fp_typ, "typical", "inputs", "database")
        fp_con = os.path.join(fp_dbs, "ARCHETYPES", "CONSTRUCTION",
                              "CONSTRUCTION_TYPES.csv")
        ct = "RES8" if use == "residential" else "COM8"
        construction = pd.read_csv(fp_con).set_index("const_type").loc[ct]
        metadata[use] = {
            "city": city, "prototype": prototype,
            "construction_year": "S8", "use_type": use,
            "year_start": int(construction.year_start),
            "year_end": int(construction.year_end),
        }
        for mode in MODES:
            fp_src = os.path.join(fp_typ, mode)
            fp_wsp = os.path.join(fp_sbx, "workspace", use, mode)
            jobs.append({
                "use_type": use, "mode": mode, "source": fp_src,
                "root": fp_sbx, "workspace": fp_wsp,
            })
    return metadata, jobs


# ----------------------------------------------------------------------- #
# simulate independent operating modes
def run_jobs(config, jobs, num_workers):

    workers = num_workers or max((os.cpu_count() or 1) // 2, 1)
    workers = min(workers, len(jobs))
    if workers == 1:
        return [run_job(config, job) for job in jobs]
    with ProcessPoolExecutor(max_workers = workers) as executor:
        futures = [executor.submit(run_job, config, job)
                   for job in jobs]
        return [future.result() for future in futures]


def run_job(config, job):
    try:
        return simulate_mode(config, job)
    except Exception as error:
        raise RuntimeError(f"{job['use_type']}/{job['mode']} failed. {error}") from error


# ----------------------------------------------------------------------- #
# summarize baselines and perturbations without averaging use types
def summarize_results(metadata, simulations, variation):

    parameter_changes = {"baseline": 0.0, "low": -variation * 100,
                         "high": variation * 100}
    rows = []
    for use in USES:
        results = {r["mode"]: r for r in simulations
                   if r["use_type"] == use}
        energy, system = prepare_energy(results)
        for scenario in SCENARIOS:
            heating, cooling = enabled_systems(scenario, system)
            reference = calculate_case(energy, heating, cooling)
            base = reference["EUF"]
            cases = create_cases(heating, cooling, variation)
            for parameter, level, fh, fc in cases:
                result = calculate_case(energy, heating, cooling, fh, fc)
                change = (result["EUF"] / base - 1) * 100 if base else np.nan
                row = {
                    **metadata[use], **system, **result,
                    "scenario": scenario, "parameter": parameter,
                    "level": level, "parameter_change_pct": parameter_changes[level],
                    "baseline_EUF": base,
                    "EUF_change_pp": (result["EUF"] - base) * 100,
                    "EUF_change_pct": change,
                }
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- #
# verify the building and use its typical non-HVAC electricity as the base
def prepare_energy(results):

    reference = results["typical"]
    keys = ["GFA_m2", "heating_efficiency", "cooling_efficiency",
            "systems", "date_hash"]
    for mode in MODES:
        if any(results[mode][key] != reference[key] for key in keys):
            raise ValueError(f"Building, HVAC supply or dates changed for {mode}")
    energy = {}
    for mode in MODES:
        parts = {**results[mode]["energy_MWh"],
                 "other": reference["energy_MWh"]["other"]}
        energy[mode] = np.array([parts[c] for c in COMPONENTS])
    metadata = {key: reference[key] for key in keys[:3]}
    return energy, metadata


def enabled_systems(scenario, system):
    return tuple(int(requested and pd.notna(system[name + "_efficiency"]))
                 for requested, name in zip(SCENARIOS[scenario], ["heating", "cooling"]))


# ----------------------------------------------------------------------- #
# create baseline and effective single-parameter cases
def create_cases(heating, cooling, variation):

    cases = [("baseline", "baseline", 1.0, 1.0)]
    for name, enabled in [("heating", heating), ("cooling", cooling)]:
        if not enabled:
            continue
        for level, sign in [("low", -1), ("high", 1)]:
            factor = 1 + sign * variation
            factors = (factor, 1.0) if name == "heating" else (1.0, factor)
            cases.append((name, level, *factors))
    return cases


def read_variation(df):
    changes = df.loc[df.parameter.ne("baseline"), "parameter_change_pct"].abs()
    if changes.empty:
        return None
    magnitude = changes.iloc[0]
    if (not 0 < magnitude < 100 or
            not np.allclose(changes, magnitude, rtol = 1e-12, atol = 0)):
        raise ValueError(
            "Expected one efficiency perturbation magnitude between 0 and 100 percent."
        )
    return magnitude / 100


# ----------------------------------------------------------------------- #
# check the experiment results before writing the baseline and sensitivity tables
def validate_results(df, city, prototype, variation):

    if (not df.city.eq(city).all() or not df.prototype.eq(prototype).all()
            or not df.construction_year.eq("S8").all()):
        raise ValueError(f"{city}: expected {prototype}/S8 comfort experiments.")
    magnitude = read_variation(df)
    if magnitude is not None and not np.isclose(magnitude, variation):
        raise ValueError(f"{city}: unexpected efficiency perturbation.")

    # check every baseline and its effective single-parameter experiments
    keys = ["use_type", "scenario", "parameter", "level"]
    indexed = df.set_index(keys)
    if not indexed.index.is_unique:
        raise ValueError(f"{city}: duplicate comfort cases.")
    expected = set()
    for use in USES:
        for scenario in SCENARIOS:
            key = (use, scenario, "baseline", "baseline")
            if key not in indexed.index:
                raise ValueError(f"{city}: missing baseline for {use}/{scenario}.")
            baseline = indexed.loc[key]
            heating, cooling = enabled_systems(scenario, baseline)
            if (baseline.heating_on, baseline.cooling_on) != (heating, cooling):
                raise ValueError(f"{city}: invalid equipment for {use}/{scenario}.")
            for name, level, _, _ in create_cases(heating, cooling, variation):
                expected.add((use, scenario, name, level))
    if set(indexed.index) != expected:
        raise ValueError(f"{city}: unexpected or missing comfort cases.")

    # check total and component flexibility before export
    columns = ["EUF", "other_EUF", "heating_EUF", "cooling_EUF"]
    values = df[columns].to_numpy()
    if not np.isfinite(values).all() or (values < -1e-10).any():
        raise ValueError(f"{city}: invalid EUF values.")


# ----------------------------------------------------------------------- #
# calculate scenario electricity and signed flexibility contributions
def calculate_case(energy, heating, cooling, fh = 1.0, fc = 1.0):

    # apply efficiency factors to enabled HVAC systems
    if not np.isfinite([fh, fc]).all() or min(fh, fc) <= 0:
        raise ValueError("Efficiency factors must be finite and positive.")
    factors = np.array([1, heating / fh, cooling / fc, heating, cooling])
    adjusted = {mode: energy[mode] * factors for mode in MODES}
    grid = adjusted["typical"].sum()
    if not np.isfinite(grid) or grid <= 0:
        raise ValueError("EUF needs a positive typical GRID denominator.")

    # calculate flexibility and its component contributions
    signed = (adjusted["excessive"] - adjusted["efficient"]) / 2
    parts = np.array([signed[0], signed[1] + signed[3],
                      signed[2] + signed[4]])
    if not np.isfinite(parts).all() or (parts < -1e-10).any():
        raise ValueError("Negative or invalid stack contribution.")
    flexibility = abs(signed.sum())

    # collect energy and flexibility indicators
    row = {
        "heating_on": heating, "cooling_on": cooling,
        "heating_factor": fh, "cooling_factor": fc,
        "flexibility_MWh": flexibility, "EUF": flexibility / grid,
    }
    for mode, values in adjusted.items():
        row[f"GRID_{mode}_MWh"] = values.sum()
        for name, value in zip(COMPONENTS, values):
            row[f"{name}_{mode}_MWh"] = value
    for name, value in zip(["other", "heating", "cooling"], parts):
        row[name + "_flexibility_MWh"] = value
        row[name + "_EUF"] = value / grid
    return row


# ----------------------------------------------------------------------- #
# parse the experiment options
def parse_option(config):

    # create the argument parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city identifier or all cities")
    parser.add_argument("--prototype", type = str, default = "PT2",
                        help = "prototype name")
    parser.add_argument("--variation", type = float, default = 0.2,
                        help = "relative efficiency perturbation")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers; zero selects CPUs")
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
    run_cities(config, args, eval_comfort)
