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


# ----------------------------------------------------------------------- #
# setup the labeled dataset
def setup_labeled_dataset(config, args, task):
    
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
    fp_dmp = os.path.join(fp_pre, "dataset", "labeled", task)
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
        print(f"Labeled dataset for {task} already exists")
        return
    
    # load the categorization
    with open(fp_cat, "r") as f:
        categorized_uid = json.load(f)[task]
    
    # load the csv files
    df_bld = pd.read_csv(fp_bld, dtype = str)
    # extract the buildings with the tag of data
    building_base = df_bld[pd.notnull(df_bld[task])]
    building_task = dict(building_base[["uid", task]].values)
    building_area = dict(building_base[["uid", "area"]].values)
    
    # filter the building and category info
    # step-1: try avoiding the tag of "~" and "#", if not enough, then keep them
    cnt = 0
    while True:
        building_temp, category_temp = {}, {}
        for category, uids in categorized_uid.items():
            category_temp[category] = []
            for uid in uids:
                tag = building_task[uid]
                if tag.startswith("#"):
                    pass  # always keep the samples with "#" tags
                if tag.startswith("~"):
                    if random.random() <= 1 - 0.005 * (2 ** cnt):
                        continue  # randomly remove queried samples
                category_temp[category].append(uid)
                building_temp[uid] = tag
        if len(building_temp) >= total_samples:
            break
        else:
            assert cnt < 10, "Not enough samples after filtering!"
            cnt += 1
    # step-2: filter out the buildings with small area and extreme area
    building_info, category_info = {}, {}
    for cat, uids in category_temp.items():
        if cat not in category_info:
            category_info[cat] = []
        area_lst = [float(building_area[uid]) for uid in uids]
        area_min = np.percentile(area_lst, 30)
        area_max = np.percentile(area_lst, 70)
        for uid in uids:
            area = float(building_area[uid])
            if area_min <= area <= area_max:
                building_info[uid] = building_temp[uid]
                category_info[cat].append(uid)
    
    # dataset division
    r_train, r_valid = np.array(division.split(":"), float) / 100
    assert r_train + r_valid == 1, "Invalid division!"

    # sampling the data
    sampled = balanced_sampling(category_info, total_samples)
    # create the dataset
    dataset = split_train_valid(sampled, building_info, r_train, r_valid)
    
    # get the uid for processing
    uid_processing = []
    for info in dataset.values():
        for k, v in info.items():
            uid_processing += list(v.keys())
    uid_processing = sorted(list(set(uid_processing)))
    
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
            img = cv.imread(fp_src)
            img = image_augmentation(img)
            # save the augmented image
            cv.imwrite(fp_dst, img)
    
    # save the dataset
    for k, v in dataset.items():
        with open(os.path.join(fp_dmp, k + ".json"), "w") as f:
            json.dump(v, f, indent = 4)


# ----------------------------------------------------------------------- #
# balanced sampling
def balanced_sampling(category_info, total_samples):
    # get the key and value
    num_informed = {k: len(v) for k, v in category_info.items()}
    num_modified = {k: np.power(v, 0.25) for k, v in num_informed.items()}
    num_required = {k: int(v / sum(num_modified.values()) * total_samples)
                    for k, v in num_modified.items()}
    # adjust the number of samples for each category
    if total_samples > sum(num_required.values()):
        # add the remaining samples to the categories with more samples
        sorted_key = sorted(num_informed.items(), key = lambda kv: kv[1], 
                            reverse = True)
        for n in range(total_samples - sum(num_required.values())):
            num_required[sorted_key[n][0]] += 1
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
def split_train_valid(sampled, building_info, r_train, r_valid):
    # initialize
    dataset_train, dataset_valid = {}, {}
    r_train_of_sample = r_train / (r_train + r_valid)
    r_valid_of_sample = r_valid / (r_train + r_valid)
    # number of samples
    n_samples = sum([len(i) for i in sampled.values()])
    # distinguish repeated samples (due to oversampling)
    renamed = {}
    for k, v in sampled.items():
        renamed[k] = []
        for i in list(set(v)):
            renamed[k] += [f"{i}@V{c}" for c in range(v.count(i))]
    # split the data
    for k, v in renamed.items():
        n = int(np.around(len(v) * r_train_of_sample))
        random.shuffle(v)
        dataset_train[k] = {i: str(building_info[i.split("@")[0]]) 
                            for i in v[:n]}
        dataset_valid[k] = {i: str(building_info[i.split("@")[0]]) 
                            for i in v[n:]}
    # adjust the splitting ratios
    while True:
        n_train = sum([len(i) for i in dataset_train.values()])
        n_valid = sum([len(i) for i in dataset_valid.values()])
        if n_train / n_valid != r_train / r_valid:
            if n_train / n_samples > r_train_of_sample:
                # randomly select a sample from train and move to valid
                k = random.choice(list(dataset_train.keys()))
                v = random.choice(list(dataset_train[k].keys()))
                if len(dataset_train[k]) > 1:  # at least one sample
                    dataset_valid[k][v] = dataset_train[k].pop(v)
            if n_valid / n_samples > r_valid_of_sample:
                # randomly select a sample from valid and move to train
                k = random.choice(list(dataset_valid.keys()))
                v = random.choice(list(dataset_valid[k].keys()))
                if len(dataset_valid[k]) > 1:  # at least one sample
                    dataset_train[k][v] = dataset_valid[k].pop(v)
        else:
            break
    # save
    dataset = {"train": dataset_train, "valid": dataset_valid}
    return dataset


# ----------------------------------------------------------------------- #
# image augmentation
def image_augmentation(image):
    
    # random flip
    if random.random() < 0.5:
        image = cv.flip(image, random.choice([-1, 0, 1]))
    
    # random rotation
    h, w = image.shape[:2]
    angle = random.uniform(-7.5, 7.5)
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
    if random.random() < 0.5:
        hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
        h, s, v = cv.split(hsv)
        # adjust saturation
        s = cv.add(s, random.randint(-30, 30))
        s[s > 255] = 255
        s[s < 0] = 0
        # adjust value (brightness)
        v = cv.add(v, random.randint(-30, 30))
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
                        default = ["ESRI"],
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

    # seed
    random.seed(0)

    # main function
    setup_labeled_dataset(config, args, task = "use_type")
    setup_labeled_dataset(config, args, task = "construction_year")
    setup_labeled_dataset(config, args, task = "height")