# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export the best validation scores for one city's attribute backbones."""

import os
import re
import json
import argparse
import configparser
import yaml
import pandas as pd


# ----------------------------------------------------------------------- #
# compare the two backbones on the selected imagery
def main(config, args):

    city = args.city
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ann = os.path.join(fp_dir, "annotation", "checkpoints")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "annotate_backbone.csv")
    os.makedirs(fp_dmp, exist_ok = True)
    with open(os.path.join(fp_ann, "selection.json")) as f:
        service = json.load(f)["map_service"]

    data = []
    for network, backbone in [("swin", "swin_v2_b"), ("resnet", "resnet50")]:
        row = {"backbone": backbone}
        for task, metric in [("cy", "macro_f1"), ("ut", "macro_f1"), ("ht", "MAE")]:
            fp_run = os.path.join(fp_ann, f"{network}-{city.lower()}-{task}",
                                  service, "latest")
            row[f"{task}_{metric.lower()}"] = best_score(fp_run, metric)
        data.append(row)

    # write the results to CSV
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = False)


# ----------------------------------------------------------------------- #
# read the best validation score after warm-up
def best_score(fp_run, metric):

    with open(os.path.join(fp_run, "local_configs.yaml")) as f:
        scheduler = yaml.safe_load(f)["scheduler"]
    warm_up = scheduler["warm_up_epochs"] if scheduler["warm_up"] else 0

    scores = []
    with open(os.path.join(fp_run, "log.txt")) as f:
        for line in f:
            epoch = re.match(r"\[epoch: (\d+)\]", line)
            if epoch and int(epoch.group(1)) >= warm_up:
                value = line.split(f"{metric}: ", 1)[1].split()[0]
                scores.append(float(value))
    return min(scores) if metric == "MAE" else max(scores)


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
