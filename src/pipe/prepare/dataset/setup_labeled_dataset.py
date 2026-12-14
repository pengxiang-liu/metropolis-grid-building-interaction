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
import cv2 as cv
import numpy as np
import pandas as pd

from tqdm import tqdm
from check_shape import check_building_shape


# ----------------------------------------------------------------------- #
# setup the labeled dataset
def setup_labeled_dataset(config, args, x):
    
    # get the arguments
    city = args.city
    total_samples = args.total_samples
    division = args.division
    map_services = args.map_services
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_sat = os.path.join(fp_pre, "imagery", "satellite")
    fp_cat = os.path.join(fp_pre, "category", "categorized_label.json")
    fp_dmp = os.path.join(fp_pre, "dataset", "labeled", x)
    fp_prj = os.path.join(fp_pre, "projection", f"{x}.csv")
    fp_img = os.path.join(fp_dmp, "image_folder")
    for f in [fp_dmp, fp_img]:
        if not os.path.exists(f):
            os.makedirs(f)
    # check if the dataset already exists
    error = []
    for i in ["train.json", "valid.json"]:
        if not os.path.exists(os.path.join(fp_dmp, i)):
            error.append(i)
    if len(error) == 0:
        print(f"Labeled dataset for {x} already exists")
        return
    
    # seed for independent dataset builds
    random.seed(0)

    # load the categorization
    with open(fp_cat, "r") as f:
        categorized_uid = json.load(f)[x]
    # load the csv files
    df_prj = pd.read_csv(fp_prj, dtype = str)
    df_bld = pd.read_csv(fp_bld, dtype = str)
    
    # filter out the buildings with irregular shape
    df_bld = df_bld[check_building_shape(df_bld)]
    # extract the buildings with the tag of data
    building_base = df_bld[pd.notnull(df_bld[x])]
    building_task = dict(building_base[["uid", f"{x}"]].values)
    building_area = dict(building_base[["uid", "area"]].values)
    
    # filter out the buildings with rare original category
    category_sort = {}
    for i, row in df_prj.iterrows():
        original, standard = row["original"], row["standard"]
        ratio = float(row["ratio"])
        if standard != "unknown" and ratio != 0:
            if standard not in category_sort:
                category_sort[standard] = []
            category_sort[standard].append((original, ratio))
    for k, v in category_sort.items():
        category_sort[k] = sorted(v, key = lambda x: x[1], reverse = True)
    category_sort = dict(sorted(category_sort.items()))
    # select the main categories based on the ratio
    category_main, s = {}, 0
    for i in range(max([len(v) for v in category_sort.values()])):
        category_main[i] = []
        for v in category_sort.values():
            if i < len(v):
                category_main[i].append(v[i][0])
                s += v[i][1]
        if s >= 0.65:
            break
    # merge the main categories into a single list
    category_list = [i for v in category_main.values() for i in v]
    # extract the buildings with the main categories
    building_temp, category_temp = {}, {}
    for category, uids in categorized_uid.items():
        if category not in category_temp:
            category_temp[category] = []
        for uid in uids:
            tag = building_task.get(uid, None)
            if uid not in building_task or tag not in category_list:
                continue
            category_temp[category].append(uid)
            building_temp[uid] = tag

    # filter out the buildings with out-of-sample area
    building_info, category_info = {}, {}
    for cat, uids in category_temp.items():
        if not uids:
            continue
        if cat not in category_info:
            category_info[cat] = []
        area_lst = [float(building_area[uid]) for uid in uids]
        area_min = np.percentile(area_lst, 25)
        area_max = np.percentile(area_lst, 75)
        for uid in uids:
            area = float(building_area[uid])
            if area_min <= area <= area_max:
                building_info[uid] = building_temp[uid]
                category_info[cat].append(uid)
    category_info = {k: v for k, v in category_info.items() if v}
    
    # dataset division
    r_train, r_valid = np.array(division.split(":"), float) / 100
    # create the dataset
    dataset = split_train_valid(
        category_info, building_info, r_train, r_valid, total_samples
    )
    
    # get the uid for processing
    uid_processing = []
    for info in dataset.values():
        for k, v in info.items():
            uid_processing += list(v.keys())
    uid_processing = sorted(list(set(uid_processing)))
    uid_training = {i for v in dataset["train"].values() for i in v}

    # share augmentation seeds across map services
    seed_augmentation = {i: random.getrandbits(64) for i in uid_processing}
    
    # copy and augment the image files
    shutil.rmtree(fp_img, ignore_errors = True)
    for mps in map_services:
        if not os.path.exists(os.path.join(fp_img, mps)):
            os.makedirs(os.path.join(fp_img, mps))
        for var in tqdm(uid_processing):
            uid = var.split("@")[0]
            fp_src = os.path.join(fp_sat, mps, uid + ".png")
            fp_dst = os.path.join(fp_img, mps, var + ".png")
            # data augmentation
            assert os.path.exists(fp_src), f"Image not found: {fp_src}"
            if var not in uid_training:
                shutil.copyfile(fp_src, fp_dst)
                continue
            img = cv.imread(fp_src)
            img = image_augmentation(img, seed = seed_augmentation[var])
            # save the augmented image
            cv.imwrite(fp_dst, img)
    
    # save the dataset
    for k, v in dataset.items():
        with open(os.path.join(fp_dmp, k + ".json"), "w") as f:
            json.dump(v, f, indent = 4)


# ----------------------------------------------------------------------- #
# balanced sampling
def balanced_sampling(category_info, total_samples, oversample = True):
    # get the key and value
    num_informed = {k: len(v) for k, v in category_info.items()}
    assert total_samples >= 0, "Invalid sample count!"
    if total_samples == 0:
        return {k: [] for k in category_info}
    assert sum(num_informed.values()) > 0, "No valid building samples!"
    if not oversample:
        assert total_samples <= sum(num_informed.values()), \
            "Not enough unique buildings for validation!"
    num_modified = {k: np.power(v, 0.25) for k, v in num_informed.items()}
    num_required = {k: int(v / sum(num_modified.values()) * total_samples)
                    for k, v in num_modified.items()}
    if not oversample:
        num_required = {k: min(v, num_informed[k])
                        for k, v in num_required.items()}
    # adjust the number of samples for each category
    sorted_key = sorted(num_informed.items(), key = lambda kv: kv[1],
                        reverse = True)
    remaining = total_samples - sum(num_required.values())
    while remaining > 0:
        for k, v in sorted_key:
            if v > 0 and (oversample or num_required[k] < v):
                num_required[k] += 1
                remaining -= 1
                if remaining == 0:
                    break
    # sampling
    sampled = {}
    for k, v in category_info.items():
        if len(v) >= num_required[k]:
            sampled[k] = random.sample(v, num_required[k])
        else:
            sampled[k] = v + random.choices(v, k = num_required[k] - len(v))
    return sampled


# ----------------------------------------------------------------------- #
# split the training and validation data
def split_train_valid(category_info, building_info, r_train, r_valid,
                      total_samples):
    # number of samples
    assert total_samples >= 2, "At least two samples are required!"
    assert 0 < r_train < 1 and 0 < r_valid < 1 and \
        np.isclose(r_train + r_valid, 1, rtol = 0, atol = 1e-12), \
        "Invalid division!"
    n_train = min(max(int(np.around(total_samples * r_train)), 1),
                  total_samples - 1)
    n_valid = total_samples - n_train
    # reserve at least one building per category for training
    category_info = {k: sorted(set(v)) for k, v in category_info.items()}
    for v in category_info.values():
        random.shuffle(v)
    category_valid = {k: v[:-1] for k, v in category_info.items()}
    sampled_valid = balanced_sampling(category_valid, n_valid,
                                      oversample = False)
    # oversample training buildings after validation selection
    uid_valid = {i for v in sampled_valid.values() for i in v}
    category_train = {k: [i for i in v if i not in uid_valid]
                      for k, v in category_info.items()}
    sampled_train = balanced_sampling(category_train, n_train)
    # distinguish repeated training samples
    dataset = {}
    for stage, sampled in [("train", sampled_train), ("valid", sampled_valid)]:
        dataset[stage] = {}
        for k, v in sampled.items():
            dataset[stage][k] = {}
            for i in sorted(set(v)):
                for c in range(v.count(i)):
                    dataset[stage][k][f"{i}@V{c}"] = str(building_info[i])
    return dataset


# ----------------------------------------------------------------------- #
# image augmentation
def image_augmentation(image, seed = None):

    rng = random if seed is None else random.Random(seed)
    
    # random flip
    if rng.random() < 0.5:
        image = cv.flip(image, rng.choice([-1, 0, 1]))
    
    # random rotation
    h, w = image.shape[:2]
    angle = rng.uniform(-7.5, 7.5)
    M = cv.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    image = cv.warpAffine(image, M, (w, h))
    # center crop to remove black borders
    angle_rad = np.deg2rad(np.abs(angle))
    crop_w = int(w * np.cos(angle_rad) - h * np.sin(angle_rad))
    crop_h = int(h * np.cos(angle_rad) - w * np.sin(angle_rad))
    if crop_w > 0 and crop_h > 0:
        start_x = (w - crop_w) // 2
        start_y = (h - crop_h) // 2
        image = image[start_y:start_y+crop_h, start_x:start_x+crop_w]
        image = cv.resize(image, (w, h)) # resize back to original dimensions
    
    # random color jitter
    if rng.random() < 0.5:
        hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
        h, s, v = cv.split(hsv)
        # adjust saturation
        s = cv.add(s, rng.randint(-30, 30))
        s[s > 255] = 255
        s[s < 0] = 0
        # adjust value (brightness)
        v = cv.add(v, rng.randint(-30, 30))
        v[v > 255] = 255
        v[v < 0] = 0
        final_hsv = cv.merge((h, s, v))
        image = cv.cvtColor(final_hsv, cv.COLOR_HSV2BGR)
    
    # return
    return image


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--total_samples", type = int, default = 5000,
                        help = "total number of samples to be generated")
    parser.add_argument("--division", type = str, default = "80:20",
                        help = "division of training and validation set")
    parser.add_argument("--map_services", type = str, nargs = "+", 
                        default = ["ESRI", "Google"],
                        help = "map service provider")
    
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
    setup_labeled_dataset(config, args, "use_type")
    setup_labeled_dataset(config, args, "construction_year")
    setup_labeled_dataset(config, args, "height")
