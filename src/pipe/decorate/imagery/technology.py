# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots the technology analysis.
"""

import os
import configparser
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------- #
# plot technology
def plot_technology(config, args):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_res = os.path.join(fp_dir, "evaluation", "technology", "results")
    fp_csv = os.path.join(fp_res, "hvac.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "imagery", "technology")
    fp_out = os.path.join(fp_dmp, "technology_analysis.png")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # load the data
    df_csv = pd.read_csv(fp_csv, index_col = 0)

    # define the rows and columns
    row = ["D", "H", "C"]
    tag = {"D": "Hot-Water", "H": "Heating", "C": "Cooling"}
    col = ["Scenario 1", "Scenario 2", "Scenario 3", "Scenario 4"]
    flag = np.zeros((len(row), len(col)))
    for n, idx in enumerate(df_csv.index):
        for i in idx.split("-"):
            if int(i[1]) != 0:
                flag[row.index(i[0]), n] = 1
    text = flag.tolist()
    for i in range(len(row)):
        for j in range(len(col)):
            text[i][j] = "yes" if flag[i, j] == 1 else "no"

    # colors
    cmap = plt.cm.tab20.colors
    colors = [cmap[3], cmap[7], cmap[1]]

    # compute the load flexibility
    data = (df_csv["wasteful"].values - df_csv["efficient"].values) * 1000
    diff = np.diff(data)
    info = np.zeros((len(row), len(col)))
    for i in range(len(row)):
        for j in range(len(col)):
            if flag[i, j] == 1:
                info[i, j] = diff[i]

    # table in plot
    fig, ax = plt.subplots(figsize = (3, 2))

    # stack bar chart 
    bottom = np.zeros(len(col))
    for i in range(len(row)):
        ax.bar(col, info[i], bottom = bottom, label = tag[row[i]], 
               width = 0.5, color = colors[i])
        bottom += info[i]
    ax.set_ylabel("Load flexibility (kWh/m²)")
    ax.legend(loc = "upper left", fontsize = 8)
    ax.set_xticks([])

    # log scale
    # ax.set_yscale("symlog", linthresh = 1e-1)

    # table
    table = ax.table(
        cellText = text, rowLabels = [tag[r] for r in row], colLabels = col,
        rowColours = colors, colColours = ["lightgray"] * len(col),
        cellLoc = "center", loc = "bottom"
    )

    # save the figure
    # plt.tight_layout()
    # plt.show()
    plt.savefig(fp_out, dpi = 300, bbox_inches = "tight", 
                pad_inches = 0.01)
    

# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["baseline", "efficient", "wasteful"],
                        help = "operating modes")
    
    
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
    plot_technology(config, args)