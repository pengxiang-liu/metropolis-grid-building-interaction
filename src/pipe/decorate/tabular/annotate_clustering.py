# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export the footprint projection and cluster annotations for one city."""

import os
import ast
import json
import argparse
import configparser
import numpy as np
import pandas as pd

from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits


# ----------------------------------------------------------------------- #
# project all city samples, preserving original distance ratios
def project_features(features):

    scale = np.sqrt(np.mean(np.var(features, axis = 0)))
    with threadpool_limits(limits = 1):
        return TSNE(
            n_components = 2, perplexity = min(40, len(features) - 1),
            max_iter = 1500, init = "pca", learning_rate = "auto",
            metric = "euclidean", random_state = 42, n_jobs = 1
        ).fit_transform(features / scale)


# ----------------------------------------------------------------------- #
# annotate the largest attribute group on the city projection
def main(config, args):

    city = args.city
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "estimation", "expertise")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_yrs = os.path.join(config.get("path", "misc"), "standardization",
                          "construction_year.csv")

    # retain the training and validation sample order
    splits = []
    for name in ["train", "valid"]:
        with open(os.path.join(fp_src, "dataset", f"{name}.json")) as f:
            samples = json.load(f)
        splits.append(pd.DataFrame(samples.values(), index = list(samples)))
    df = pd.concat(splits, verify_integrity = True)
    df.index.name = "uid"
    features = np.asarray([
        ast.literal_eval(x) if isinstance(x, str) else x for x in df.footprint
    ], dtype = float)

    # assign group members to the saved medoids in the original latent space
    groups = df.groupby(["use_type", "construction_year"])
    key = groups.size().idxmax()
    members = groups.indices[key]
    with open(os.path.join(fp_src, "expert", "reference.json")) as f:
        reference = json.load(f)
    medoids = [uid for uid in reference[str(key)]["uid"] if uid != "PT2"]
    centers = [df.index.get_loc(uid) for uid in medoids]
    labels = np.asarray([f"C{i + 1:02d}" for i in range(len(medoids))])
    distances = np.linalg.norm(
        features[members, None] - features[centers], axis = 2
    )

    points = project_features(features)
    result = pd.DataFrame(points.astype(float), index = df.index,
                          columns = ["tsne_1", "tsne_2"])
    result.loc[df.index[members], "cluster"] = labels[distances.argmin(axis = 1)]
    result.loc[medoids, "medoid"] = labels
    result["use_type"] = df.use_type
    years = pd.read_csv(fp_yrs).groupby(city).original
    periods = years.min().astype(str) + "-" + years.max().astype(str)
    result["period"] = df.construction_year.map(periods)
    os.makedirs(fp_dmp, exist_ok = True)
    result.to_csv(os.path.join(fp_dmp, "annotate_clustering.csv"))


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
