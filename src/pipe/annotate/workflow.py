# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script annotates building attributes for the project.
"""

import os
import sys
import configparser
import argparse
import random
import json
import numpy as np
import pandas as pd

from prediction.train_network import *
from prediction.infer_architecture import *
from prediction.infer_geometry import *
from inquiry.ground_truth import *


# ----------------------------------------------------------------------- #
# annotate building attributes
def annotate_building_attribute(config, args, overwrite = True):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_sam = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_dst = os.path.join(fp_dir, "annotation")
    # check if the annotation already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Annotation already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return
    
    # get the collection of unique building IDs
    uid_collection = []
    for n in ["train", "valid"]:
        with open(os.path.join(fp_sam, n + ".json"), "r") as f:
            data = json.load(f)
        uid_collection += list(data.keys())
    # remove the duplicates
    uid_collection = np.unique(uid_collection).tolist()

    # workflow of completion
    predict_building_parameters(config, args, uid_collection)
    inquire_building_parameters(config, args, uid_collection)
    merge_information(config, args, uid_collection)


# ----------------------------------------------------------------------- #
# train backbone
def predict_building_parameters(config, args, uid_collection):

    # get the arguments
    city = args.city

    # training pipeline
    cfgs = [
        f"resnet-metropolis_{city.lower()}_ut",
        f"resnet-metropolis_{city.lower()}_cy",
        f"resnet-metropolis_{city.lower()}_ht",
        f"vae-metropolis_{city.lower()}_fp"
    ]
    # pre-train backbone for each configuration
    for i in cfgs:
        run_training_script(config, args, i)
    
    # infer the architecture parameters
    infer_use_type(config, args, resnet50, uid_collection)
    infer_construction_year(config, args, resnet50, uid_collection)
    infer_height(config, args, resnet50, uid_collection)
    # infer footprint features
    infer_footprint_feature(config, args, vanilla_vae, uid_collection)


# ----------------------------------------------------------------------- #
# inquire building parameters
def inquire_building_parameters(config, args, uid_collection):
    # inquire the original parameters
    get_original_parameters(config, args, uid_collection)
    # inquire the standard parameters
    get_standard_parameters(config, args, uid_collection)


# ----------------------------------------------------------------------- #
# fulfill information
def merge_information(config, args, uid_collection):

    # get the arguments
    city = args.city  # city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_prj = os.path.join(fp_dir, "preparation", "projection")
    fp_dmp = os.path.join(fp_dir, "annotation")
    fp_pre = os.path.join(fp_dmp, "prediction")
    fp_inq = os.path.join(fp_dmp, "inquiry")
    fp_out = os.path.join(fp_dmp, "parameters.json")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # project
    rule = {}
    for task in ["use_type", "construction_year"]:
        rule[task] = {}
        df = pd.read_csv(os.path.join(fp_prj, f"{task}.csv"), dtype = str)
        # update mapping rules
        for i in range(len(df)):
            v_original = df.iloc[i]["original"]
            v_standard = df.iloc[i]["standard"]
            ratio = df.iloc[i]["ratio"]
            if v_standard != "unknown":
                if v_standard not in rule[task]:
                    rule[task][v_standard] = {}
                rule[task][v_standard][v_original] = float(ratio)
        # normalize
        for k, v in rule[task].items():
            v_total = sum(v.values())
            if v_total != 0:
                rule[task][k] = {k2: v2 / v_total for k2, v2 in v.items()}
            else:
                rule[task][k] = {k2: 1 / len(v) for k2 in v.keys()}
    # re_project
    def re_project(rule, task, v_standard):
        assert v_standard in rule[task], "Invalid request!"
        info = rule[task][v_standard]
        population, weights = list(info.keys()), list(info.values())
        return random.choices(population, weights = weights)[0]

    # get all available parameters
    para = {"predict": {}, "inquire": {}}
    for k in ["use_type", "construction_year", "height", "footprint"]:
        fp = os.path.join(fp_pre, f"{k}.csv")
        df = pd.read_csv(fp, index_col = 0)
        para["predict"][k] = df.set_index("uid").to_dict(orient = "index")
    for k in ["original", "standard"]:
        fp = os.path.join(fp_inq, f"{k}.csv")
        df = pd.read_csv(fp, index_col = 0)
        para["inquire"][k] = df.set_index("uid").to_dict(orient = "index")

    # merge
    data = {uid: {} for uid in uid_collection}
    for uid in tqdm(uid_collection):
        # use-type and construction-year
        for k in ["use_type", "construction_year"]:
            prediction = para["predict"][k][uid][k]
            v_original = para["inquire"]["original"][uid][k]
            v_standard = para["inquire"]["standard"][uid][k]
            if v_original != "unknown" and v_standard != "unknown":
                value = f"{v_standard} ({v_original})"
            if v_original != "unknown" and v_standard == "unknown":
                value = f"{prediction} ({v_original})"
            if v_original == "unknown" and v_standard == "unknown":
                value = f"{prediction} ({re_project(rule, k, prediction)})"
            data[uid][k] = value
        # height
        for k in ["height"]:
            guess = para["predict"][k][uid][k]
            truth = para["inquire"]["original"][uid][k]
            value = truth if truth != "unknown" else guess
            if isinstance(value, str):
                if any([value.startswith(x) for x in ["#", "~"]]):
                    value = value[1:]
            data[uid][k] = str(np.max((np.round(float(value) / 3) * 3, 3)))
        # footprint
        for k in ["footprint"]:
            data[uid][k] = para["predict"][k][uid].get("feature")
        # deviation
        for k in ["deviation"]:
            value = []
            for v in ["use_type", "construction_year"]:
                if para["inquire"]["standard"][uid][v] == "unknown":  # predicted
                    value.append(1 - para["predict"][v][uid]["confidence"])
                else:  # check consistency
                    guess = para["predict"][v][uid][v]
                    truth = para["inquire"]["standard"][uid][v]
                    value.append(1 - int(guess == truth))
            for v in ["height"]:
                if para["inquire"]["standard"][uid][v] == "unknown":  # predicted
                    value.append(0.1)  # assumed 10% deviation
                else:
                    guess = para["predict"][v][uid][v]
                    truth = para["inquire"]["original"][uid][v]
                    if any([truth.startswith(x) for x in ["#", "~"]]):
                        truth = truth[1:]
                    truth = float(truth)
                    value.append(round(abs(guess - truth) / truth, 3))
            data[uid][k] = str(value)

    # save the merged data
    with open(fp_out, "w") as f:
        json.dump(data, f, indent = 4)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--map_service", type = str, default = "ESRI",
                        help = "map service provider")
    parser.add_argument("--map_feature", type = str, default = "building",
                        help = "map feature provider")
    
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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # modify system path
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import deepvision
    from deepvision.network import resnet50, vanilla_vae

    # seed
    random.seed(0)

    # main function
    annotate_building_attribute(config, args)