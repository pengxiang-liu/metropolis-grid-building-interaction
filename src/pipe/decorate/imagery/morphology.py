# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots the morphology heatmap.
"""

import os
import configparser
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.collections import PatchCollection


# ----------------------------------------------------------------------- #
# plot the morphology heatmap
def plot_morphology_heatmap(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_csv = os.path.join(config.get("path", "misc"), "standardization", 
                          "construction_year.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_res = os.path.join(fp_dir, "evaluation", "morphology", "results")
    fp_euf = os.path.join(fp_res, "energy_use_flexibility.csv")
    fp_eui = os.path.join(fp_res, "energy_use_intensity.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "imagery", "morphology")
    fp_out = os.path.join(fp_dmp, "morphology_heatmap.png")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # get the content for construction year
    df = pd.read_csv(fp_csv, dtype = str)
    content = {i: [] for i in sorted(list(set(df[city].values)))}
    if "unknown" in content:
        content.pop("unknown")
    for i in range(len(df)):
        v = df[city].values[i]
        if v in content:
            content[v].append(df["original"].values[i])
    for k, v in content.items():
        if k == "STANDARD1":
            content[k] = "Hist."
        else:
            year_start, year_end = v[0], v[-1]
            if int(year_end) - int(year_start) <= 10:
                content[k] = f"{year_start[2:]}s"
            else:
                content[k] = f"{year_start[2:]}-{year_end[2:]}"

    # read the data
    df_euf = pd.read_csv(fp_euf, index_col = 0)
    df_eui = pd.read_csv(fp_eui, index_col = 0)
    # get the keys from the dataframes
    ut_keys = [i[0].upper() for i in df_euf.index.tolist()]
    cy_keys = [content[i] for i in df_euf.columns.tolist()]

    # create meshgrid for the heatmap
    x, y = np.meshgrid(np.arange(len(cy_keys)), np.arange(len(ut_keys)))
    
    # use the flexibility values to determine the radius of the circles
    s = df_euf.values / 2
    r = s / np.max(s) * 0.35 + 0.05
    
    # use the energy use intensity values to determine the color of the circles
    c = []
    for i in range(len(ut_keys)):
        v_min = np.min(df_eui.values[i, :])
        v_max = np.max(df_eui.values[i, :])
        if v_max == v_min:
            row = np.zeros_like(df_eui.values[i, :])
        else:
            row = (df_eui.values[i, :] - v_min) / (v_max - v_min)
        c.append(row)
    c = np.array(c)

    # calculate mean and std
    mean = np.mean(df_euf.values / 2, axis = 1)
    std = np.std(df_euf.values / 2, axis = 1)

    # plot the heatmap
    fig, ax = plt.subplots()
    
    # create circles with the corresponding radius and color
    circles = [plt.Circle((j, i), radius = k) for k, j, i in 
               zip(r.flat, x.flat, y.flat)]
    ax.add_collection(PatchCollection(
        circles, array = c.flat, cmap = "RdYlGn_r", alpha = 0.8
    ))

    # set ticks at circle centers and draw grid lines between cells
    ax.set_xticks(np.arange(len(cy_keys)))
    ax.set_yticks(np.arange(len(ut_keys)))
    ax.set_xticklabels(cy_keys)
    ax.set_yticklabels(ut_keys)
    ax.set_xticks(np.arange(len(cy_keys) + 1) - 0.5, minor = True)
    ax.set_yticks(np.arange(len(ut_keys) + 1) - 0.5, minor = True)
    ax.grid(which = "minor", color = "lightgray", linestyle = "-", linewidth = 0.8)
    ax.tick_params(which = "minor", bottom = False, left = False)
    ax.set_xlim(-0.5, len(cy_keys) - 0.5)
    ax.set_ylim(len(ut_keys) - 0.5, -0.5)
    ax.set_aspect("equal")

    # add mean and std as text annotations
    for i in range(len(ut_keys)):
        ax.text(len(cy_keys) - 0.3, i, f"{mean[i]:.2f}±{std[i]:.2f}", 
                va = "center", ha = "left")

    # save the figure
    # plt.tight_layout()
    # plt.show()
    plt.savefig(fp_out, dpi = 300, bbox_inches = "tight", pad_inches = 0.01)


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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    
    # global settings
    plt.rc("font", family = "Times New Roman")

    # main function
    plot_morphology_heatmap(config, args)
