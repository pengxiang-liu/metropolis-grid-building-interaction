# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Export median and interquartile EUF responses by envelope parameter.
"""

import os
import configparser
import argparse
import pandas as pd
import numpy as np


# envelope parameters in the simulation order
PARAMETERS = [
    "U-wall", "U-roof", "U-win", "SA-wall", "SA-roof", "SHGC", "WWR",
    "ACH50",
]


# ----------------------------------------------------------------------- #
# export the evaluation results of envelope parameters
def main(config, args):

    # get the arguments
    city = args.city
    prototype = args.prototype
    variation = args.variation
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "evaluation", "envelope")
    fp_csv = os.path.join(fp_src, "sensitivity.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "evaluate_envelope.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    # summarize the construction periods after validating the perturbation
    df = summarize_responses(
        pd.read_csv(fp_csv), city, prototype, variation
    )
    df.to_csv(fp_out, index = False)


# ----------------------------------------------------------------------- #
# summarize each parameter's era-specific relative EUF response
def summarize_responses(df, city, prototype = "PT2", variation = 0.05):

    if not 0 < variation < 1:
        raise ValueError("Variation must be in (0, 1).")

    # check the complete set of single-parameter experiments
    keys = ["use_type", "parameter", "level", "construction_year"]
    expected = pd.MultiIndex.from_product([
        ["residential", "business"], PARAMETERS, ["low", "high"],
        [f"S{i}" for i in range(1, 9)],
    ], names = keys)
    indexed = df.set_index(keys)
    if not indexed.index.is_unique or set(indexed.index) != set(expected):
        raise ValueError(f"{city}: incomplete or duplicate experiments.")

    # check the city, perturbation and baseline normalization
    variation_pct = variation * 100
    changes = np.where(df.level == "low", -variation_pct, variation_pct)
    if (not df.city.eq(city).all() or not df.prototype.eq(prototype).all()
            or not np.allclose(df.parameter_change_pct, changes,
                               rtol = 0, atol = 1e-8)):
        raise ValueError(
            f"{city}: expected {prototype} perturbations of +/-{variation_pct:g}%."
        )
    values = df[["EUF", "baseline_EUF", "EUF_change_pct"]]
    if (not np.isfinite(values).all().all()
            or not df.baseline_EUF.gt(0).all()):
        raise ValueError(f"{city}: invalid EUF values or baselines.")
    relative = (df.EUF / df.baseline_EUF - 1) * 100
    # Allow rounding in serialized EUF values, including responses near zero.
    if not np.allclose(df.EUF_change_pct, relative, rtol = 0, atol = 1e-7):
        raise ValueError(f"{city}: invalid relative EUF responses.")

    # compute the median and linearly interpolated quartiles over the eight periods
    grouped = df.groupby(keys[:3], sort = False)
    result = grouped.agg(
        n_eras = ("construction_year", "nunique"),
        parameter_change_pct = ("parameter_change_pct", "first"),
        EUF_median_pct = ("EUF_change_pct", "median"),
    )
    quartiles = grouped.EUF_change_pct.quantile(
        [0.25, 0.75], interpolation = "linear"
    ).unstack()
    result["EUF_p25_pct"] = quartiles[0.25]
    result["EUF_p75_pct"] = quartiles[0.75]
    result = result.reset_index()
    result.insert(0, "city", city)
    return result


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--prototype", type = str, default = "PT2",
                        help = "prototype name")
    parser.add_argument("--variation", type = float, default = 0.05,
                        help = "relative perturbation as a fraction (0.05 for +/-5%%)")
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
    main(config, args)
