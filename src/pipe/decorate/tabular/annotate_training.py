# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports one city's training curves and validation confusion matrices.
"""

import os
import sys
import re
import configparser
import argparse
import json
import yaml
import pandas as pd


# ----------------------------------------------------------------------- #
# export training log
def main(config, args):
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    from deepvision.configure import build_config

    # get arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_est = os.path.join(fp_dir, "estimation", "prediction", "checkpoints")
    fp_ann = os.path.join(fp_dir, "annotation", "checkpoints")
    fp_sel = os.path.join(fp_ann, "selection.json")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # training log paths
    with open(fp_sel, "r") as f:
        selection = json.load(f)
    metrics = {"cy": "macro_f1", "ut": "macro_f1", "ht": "MAE", "es": "es_MAE"}
    for task, metric in metrics.items():
        model = {} if task == "es" else {"network": "swin", "backbone": "swin_v2_b"}
        cfg = build_config(city, task, **selection, **model)
        fp_ckp = fp_est if task == "es" else fp_ann
        fp_run = os.path.join(fp_ckp, cfg["output"]["folder"], "latest")
        fp_log = os.path.join(fp_run, "log.txt")
        fp_out = os.path.join(fp_dmp, f"annotate_log_{task}.csv")

        # read the validation metric at each logged epoch
        field = "[es] MAE" if task == "es" else metric
        data = []
        with open(fp_log, "r") as f:
            for line in f:
                epoch = re.match(r"\[epoch: (\d+)\]", line)
                if epoch:
                    value = line.split(f"{field}: ", 1)[1].split()[0]
                    data.append((int(epoch.group(1)), float(value)))
        df = pd.DataFrame(data, columns = ["epoch", metric])
        df.to_csv(fp_out, index = False)

        if task in ["ut", "cy"]:
            export_confusion_matrix(fp_run, fp_dmp, city, task, df)


# ----------------------------------------------------------------------- #
# export the confusion matrix for the best validation epoch
def export_confusion_matrix(fp_run, fp_dmp, city, task, df):

    with open(os.path.join(fp_run, "local_configs.yaml"), "r") as f:
        cfg = yaml.safe_load(f)
    scheduler = cfg["scheduler"]
    warm_up = scheduler["warm_up_epochs"] if scheduler["warm_up"] else 0
    scores = df.loc[df["epoch"] >= warm_up]
    epoch = scores.loc[scores["macro_f1"] == scores["macro_f1"].max(), "epoch"].max()

    target = cfg["dataset"][f"metropolis_{task}"]["structure"]["target"]
    with open(os.path.join(target["label_dir"], "valid.json"), "r") as f:
        labels = list(json.load(f))

    # stdout records the normalized rows in validation label order
    matrix = []
    selected = False
    with open(os.path.join(fp_run, "stdout.txt"), "r") as f:
        for line in f:
            if line.startswith("Epoch: ["):
                selected = line.startswith(f"Epoch: [{epoch}]")
            elif selected and line.strip() == "confusion_matrix:":
                for i in range(len(labels)):
                    row = re.match(r"-\s+(\d+): (\[.*\])", next(f, ""))
                    if not row or int(row.group(1)) != i:
                        break
                    matrix.append(json.loads(row.group(2)))
                break
    if len(matrix) != len(labels) or any(len(row) != len(labels) for row in matrix):
        raise ValueError(f"Incomplete confusion matrix for {city} {task} at epoch {epoch}")

    df = pd.DataFrame(matrix, index = labels, columns = labels)
    fp_out = os.path.join(fp_dmp, f"annotate_confusion_{task}.csv")
    df.to_csv(fp_out, index_label = "true_class", float_format = "%.4f")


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
