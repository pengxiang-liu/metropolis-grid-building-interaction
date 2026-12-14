# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script sets up the labeled dataset for building parameter estimation
during the pre-training stage.
"""

import os
import configparser
import argparse
import random
import shutil
import json
import itertools
import numpy as np
import pandas as pd

from tqdm import tqdm
from scipy.optimize import minimize
from scipy.optimize import Bounds, LinearConstraint
from check_shape import check_building_shape


# ----------------------------------------------------------------------- #
# setup the sampled dataset
def setup_sampled_dataset(config, args):
    
    # get the arguments
    city = args.city
    total_samples = args.total_samples
    ratio_labeled = args.ratio_labeled
    division = args.division
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_cat = os.path.join(fp_pre, "category", "categorized_label.json")
    fp_dmp = os.path.join(fp_pre, "dataset", "sampled")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # check if the dataset already exists
    error = []
    for i in ["train.json", "valid.json"]:
        if not os.path.exists(os.path.join(fp_dmp, i)):
            error.append(i)
    if len(error) == 0:
        print("Sampled dataset already exists")
        return
    
    # seed for independent dataset builds
    random.seed(0)

    # load the categorization
    with open(fp_cat, "r") as f:
        categorization = json.load(f)
    # load the csv files
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    # filter out the buildings with irregular shape
    df_fil = df_bld[check_building_shape(df_bld)]
    assert not df_fil.empty, "No valid building samples after filtering!"
    # filter out the buildings with small and extreme area
    area_bld = df_fil["area"].astype(float)
    area_min = np.percentile(area_bld, 25)
    area_max = np.percentile(area_bld, 75)
    df_fil = df_fil[(area_bld >= area_min) & (area_bld <= area_max)]

    # labeled_data
    n_labeled = int(total_samples * ratio_labeled)
    labeled_data = sample_on_labeled_data(n_labeled, df_fil, categorization)
    # unknown_data
    n_unknown = total_samples - n_labeled
    unknown_data = sample_on_unknown_data(n_unknown, df_fil, labeled_data)

    # merge the data
    uid_sampled = labeled_data + unknown_data

    # ensure that the sampled dataset contains a specific uid for debugging
    uid_debug = "OSM_R3174704"
    if uid_debug in set(df_bld["uid"].values.tolist()):
        if uid_debug not in uid_sampled:
            uid_sampled[random.randint(0, total_samples - 1)] = uid_debug

    # shuffle the data
    random.shuffle(uid_sampled)

    # dataset division
    r_train, r_valid = np.array(division.split(":"), float) / 100
    assert r_train + r_valid == 1, "Invalid division!"
    n_train = int(total_samples * r_train)
    n_valid = int(total_samples * r_valid)

    # split the data
    uid_train, uid_valid = uid_sampled[:n_train], uid_sampled[n_train:]
    dataset_train, dataset_valid = {}, {}
    # create a mapping from uid to index
    uid2ind = dict(zip(df_bld.uid.to_list(), df_bld.index.to_list()))
    for i in tqdm(uid_sampled):
        df = df_bld.iloc[int(uid2ind[i])]
        assert df["uid"] == i, "Wrong index!"
        attributes = {k: str(v) for k, v in dict(df).items()}
        if i in uid_train:
            dataset_train[i] = attributes
        if i in uid_valid:
            dataset_valid[i] = attributes
    
    # save the data
    with open(os.path.join(fp_dmp, "train.json"), "w") as f:
        json.dump(dataset_train, f, indent = 4)
    with open(os.path.join(fp_dmp, "valid.json"), "w") as f:
        json.dump(dataset_valid, f, indent = 4)


# ----------------------------------------------------------------------- #
# sample on labeled data
def sample_on_labeled_data(n_labeled, df_fil, categorization):

    # get the categorized uids
    uid_ut = categorization["use_type"]
    uid_cy = categorization["construction_year"]
    uid_ht = categorization["height"]
    # remove the uids that are not in the filtered dataframe
    uid_va = set(df_fil["uid"].values.tolist())
    uid_ut = {k: sorted(set(v) & uid_va) for k, v in uid_ut.items()}
    uid_cy = {k: sorted(set(v) & uid_va) for k, v in uid_cy.items()}
    uid_ht = {k: sorted(set(v) & uid_va) for k, v in uid_ht.items()}

    # get the uid with double labels
    double_labeled_uid = {}
    for key_ut, val_ut in uid_ut.items():
        for key_cy, val_cy in uid_cy.items():
            intersection = sorted(set(val_ut) & set(val_cy))
            double_labeled_uid[f"{key_ut}_{key_cy}"] = intersection
    # get the uid with single label
    single_labeled_uid = {}
    for key_ut, val_ut in uid_ut.items():
        nested = list(uid_cy.values()) + list(uid_ht.values())
        uid_rm = list(itertools.chain(*nested))
        single_labeled_uid[key_ut] = sorted(set(val_ut) - set(uid_rm))
    for key_cy, val_cy in uid_cy.items():
        nested = list(uid_ut.values()) + list(uid_ht.values())
        uid_rm = list(itertools.chain(*nested))
        single_labeled_uid[key_cy] = sorted(set(val_cy) - set(uid_rm))
    for key_ht, val_ht in uid_ht.items():
        nested = list(uid_ut.values()) + list(uid_cy.values())
        uid_rm = list(itertools.chain(*nested))
        single_labeled_uid[key_ht] = sorted(set(val_ht) - set(uid_rm))
    # merge
    categorized_uid = {**double_labeled_uid, **single_labeled_uid}

    # minimum variance sampling
    dataset = min_variance_sampling(categorized_uid, n_labeled)
    return list(itertools.chain(*dataset.values()))


# ----------------------------------------------------------------------- #
# sample on unknown data
def sample_on_unknown_data(n_unknown, df_fil, labeled_data):
    
    # get the original and informed uids
    uid_original = set(df_fil["uid"].values.tolist())
    uid_informed = set(labeled_data)
    # calculate the difference to get the remained uids
    uid_remained = sorted(uid_original - uid_informed)
    assert len(uid_remained) >= n_unknown, "Not enough unknown data!"
    # random sampling
    return random.sample(uid_remained, n_unknown)


# ----------------------------------------------------------------------- #
# minimum variance sampling
def min_variance_sampling(categorized_uid, size_of_dataset):
    """
    Minimum variance sampling for the dataset.
    Args:
        categorized_uid (dict): The categorized building IDs.
        size_of_dataset (int): The total number of samples to be drawn.
        task (str): The task for which the samples are drawn.
    Returns:
        sampled (dict): The balanced sampled dataset.
    """
    
    # get the key and value
    key = list(categorized_uid.keys())
    num = [len(i) for i in categorized_uid.values()]
    # check if the number of samples is enough
    assert sum(num) >= 100, "Too few data!"
    if sum(num) >= size_of_dataset:
        num_train_valid = size_of_dataset
    else:
        num_train_valid = int(sum(num) / 100) * 100
        print(f"The number of samples is not enough for the task, "
              f"using {num_train_valid} samples instead.")

    # get the key with the maximum num
    max_num_key = key[num.index(max(num))]
    # down-sample by minimizing the variance
    lb, ub = [0] * len(key), num
    bounds = Bounds(lb, ub)
    x0 = [0] * len(key)
    constr = LinearConstraint([[1] * len(key)], [num_train_valid], 
                              [num_train_valid])
    res = minimize(lambda x: np.var(x), x0, bounds = bounds, 
                   constraints = constr)
    sample_num = dict(zip(key, res.x.astype(int)))
    sample_num[max_num_key] += num_train_valid - sum(sample_num.values())

    # randomly sample the categorized_uid
    sampled = {}
    for k, v in categorized_uid.items():
        sampled[k] = random.sample(v, sample_num[k])
    return sampled


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--total_samples", type = int, default = 10000,
                        help = "total number of samples to be generated")
    parser.add_argument("--ratio_labeled", type = float, default = 0.25,
                        help = "ratio of labeled samples in the dataset")
    parser.add_argument("--division", type = str, default = "80:20",
                        help = "division of training and validation set")
    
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
    setup_sampled_dataset(config, args)
