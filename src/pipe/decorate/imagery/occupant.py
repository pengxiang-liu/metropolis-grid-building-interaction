# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots the occupant analysis.
"""

import os
import configparser
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------- #
# plot occupant
def plot_occupant(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_res = os.path.join(fp_dir, "evaluation", "occupant", "results")
    fp_dmp = os.path.join(fp_dir, "decoration", "imagery", "occupant")
    fp_out = os.path.join(fp_dmp, "occupant_analysis.png")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # colors
    colors = ["#8FA2CD", "#CC976B", "#E07F86", "#F8BC7E"]

    # load the data
    data = {}
    y_min, y_max = 0, 0
    for f in os.listdir(fp_res):
        name = f.split(".")[0]
        temp = pd.read_csv(os.path.join(fp_res, f), index_col = 0)
        text = list(temp.index.values)
        lhs = (temp.values[:,1] - temp.values[:,0]) / temp.values[:,1] * 100
        lhs = np.abs(lhs) * (-1)
        y_min = min(y_min, np.min(lhs))
        rhs = (temp.values[:,1] - temp.values[:,2]) / temp.values[:,1] * 100
        rhs = np.abs(rhs)
        data[name] = np.stack([rhs, lhs], axis = 1)
        y_max = max(y_max, np.max(rhs))
    
    # plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize = (3, 3.5), layout = "constrained")
    x = np.arange(len(data))
    width = 0.2
    for i, (name, temp) in enumerate(data.items()):
        for j, value in enumerate(temp):
            rec1 = ax1.bar(
                x[i] + j * width, value[0], width = width, color = colors[j],
                edgecolor = "black", linewidth = 1.0
            )
            rec2 = ax2.bar(
                x[i] + j * width, value[1], width = width, color = colors[j],
                edgecolor = "black", linewidth = 1.0
            )
            ax1.bar_label(rec1, fmt = "%.1f", padding = 3, fontsize = 8)
            ax2.bar_label(rec2, fmt = "%.1f", padding = 3, fontsize = 8)
    # set the x-axis labels
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(["Commercial", "Residential"], fontsize = 10)
    ax2.tick_params(top = True, labeltop = True, bottom = False, labelbottom = False)
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels([])
    # set the y-axis labels
    ax1.set_ylabel("Flexibility increase (%)", fontsize = 10)
    ax2.set_ylabel("Flexibility decrease (%)", fontsize = 10)
    # set the y-axis limits
    ax1.set_ylim(0, y_max * 1.2)
    ax2.set_ylim(y_min * 1.2, 0)
    # legend
    # ax1.legend(text, loc = "upper left", fontsize = 8)
    # ax2.legend(text, loc = "lower left", fontsize = 8)

    # adjust the layout
    fig.align_ylabels()

    # save the figure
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
    plot_occupant(config, args)
