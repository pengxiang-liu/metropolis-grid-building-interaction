# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export validation accuracy and fitting status of the four RC models."""

import os
import json
import argparse
import configparser
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------- #
# retain all combinations, marking the active models with valid metrics
def main(config, args):

    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_src = os.path.join(fp_dir, "estimation", "distillation")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    os.makedirs(fp_dmp, exist_ok = True)

    rows = []
    for model in ["1R1C", "2R1C", "3R1C", "2R2C"]:
        fp_model = os.path.join(fp_src, model)
        for archetype in sorted(os.listdir(fp_model)):
            for mode in ["heating", "cooling"]:
                fp = os.path.join(fp_model, archetype, mode)
                with open(os.path.join(fp, "surrogate.json")) as f:
                    parameters = json.load(f)
                df = pd.read_csv(os.path.join(fp, "metric.csv"))
                metric = df.loc[
                    df.target.eq("GRID") & df.period.eq("validation")
                ].iloc[0]
                status = parameters["status"]
                n_hour, cvrmse = int(metric.n_hour), metric["CVRMSE(%)"]
                rows.append({
                    "city": args.city, "model": model,
                    "archetype": archetype, "mode": mode,
                    "status": status, "n_hour": n_hour,
                    "CVRMSE(%)": cvrmse,
                    "valid": status == "active" and n_hour > 0
                    and np.isfinite(cvrmse),
                })
    df = pd.DataFrame(rows)
    fp_out = os.path.join(fp_dmp, "estimate_surrogate.csv")
    df.to_csv(fp_out, index = False)
    print(f"{args.city}: {df.valid.sum()}/{len(df)} valid RC models.")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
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
