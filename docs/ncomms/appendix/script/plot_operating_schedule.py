# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots building operating schedules for different use types.
"""

import os
import configparser
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from glob import glob
from tqdm import tqdm
from matplotlib.lines import Line2D


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_src = os.path.join(config.get("path", "misc"), "architecture", "*",
                          "database", "ARCHETYPES", "USE", "SCHEDULES",
                          "SCHEDULES_LIBRARY")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "operating_schedule.png")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # palettes and keywords
    palettes = ["#6A3D9A", "#009E73", "#E69F00", "#CC79A7",
                "#56B4E9", "#666666", "#D55E00", "#0072B2"]
    keywords = ["occupancy", "appliances", "lighting", "processes",
                "hot_water", "servers", "heating", "cooling"]

    # visualize data
    use_types = sorted({os.path.splitext(os.path.basename(f))[0]
                        for f in glob(os.path.join(fp_src, "*.csv"))})
    fig = plt.figure(figsize = (8.5, 11), constrained_layout = True)
    fig.get_layout_engine().set(w_pad = 0.01, h_pad = 0.01,
                                wspace = 0.02, hspace = 0.02)
    plots, legend = fig.subfigures(2, 1, height_ratios = [1, 0.03])
    figs = plots.subfigures(5, 2)
    for i, use_type in enumerate(tqdm(use_types)):
        subfig = figs[i // 2, i % 2]
        subfig.suptitle(
            f"({chr(97 + i)}) {use_type.title().replace('_', ' ')}",
            fontsize = 10, fontweight = "bold"
        )
        files = glob(os.path.join(fp_src, f"{use_type}.csv"))
        df_day = load_schedule(files, keywords)
        plot_use_type(df_day, subfig.subplots(4, 2), palettes, keywords)

    # legend
    handles = [Line2D([0], [0], color = palettes[i], lw = 2)
               for i in range(len(keywords))]
    legend.legend(
        loc = "center", ncol = len(keywords), mode = "expand",
        bbox_to_anchor = (0, 0, 1, 1), borderaxespad = 0,
        fancybox = True, handles = handles,
        labels = [k.replace("hot_", "") for k in keywords],
        prop = {"size": 8}
    )

    # save the figure
    fig.savefig(fp_out, dpi = 300, bbox_inches = "tight", pad_inches = 0.01)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# select the lower middle curve by its 72-hour total
def load_schedule(files, keywords):

    # align the hours and encode HVAC states
    hours = [f"{day}_{h:02d}" for day in ["Weekday", "Saturday", "Sunday"]
             for h in range(24)]
    mappings = {"OFF": 0, "SETBACK": 0.5, "SETPOINT": 1}
    frames = []
    for f in sorted(files):  # city name breaks ties in the totals
        df = pd.read_csv(f, index_col = "hour").loc[hours, keywords]
        for key in ["heating", "cooling"]:
            df[key] = df[key].map(mappings)
        frames.append(df)

    # retain an actual city curve for each indicator
    totals = pd.DataFrame([df.sum() for df in frames])
    df_day = pd.DataFrame(index = hours)
    for key in keywords:
        city = totals[key].sort_values(kind = "stable").index[
            (len(frames) - 1) // 2
        ]
        df_day[key] = frames[city][key]
    return df_day


# ----------------------------------------------------------------------- #
# plot use type
def plot_use_type(df_day, axs, palettes, keywords):

    # operation schedules
    for i, key in enumerate(keywords):
        ax = axs[i // 2, i % 2]
        y = df_day[key].to_numpy()
        xt = np.arange(0, 73, 12)
        for j, day in enumerate(["Weekday", "Saturday", "Sunday"]):
            x = np.arange(24) + 24 * j
            if j != 0:  # splitting line
                ax.axvline(x = 24 * j, color = "k", linestyle = ":",
                           linewidth = 0.6)
            ax.step(x + 0.5, y[j * 24: (j + 1) * 24], where = "mid",
                    linewidth = 1, color = palettes[i])
        # axes
        if key in ["heating", "cooling"]:
            ax.set_yticks([0, 0.5, 1], labels = ["Off", "SB", "SP"])
            ax.set_ylim(-0.1, 1.1)
        else:
            ax.yaxis.set_major_formatter('{x:.2f}')
            ax.set_ylim(y.min() - 0.1, y.max() + 0.1)
            ax.locator_params(axis = "y", nbins = 2, min_n_ticks = 1)
        ax.set_xlim(-0.5, 72.5)
        ax.tick_params(pad = 1, length = 2)
        ax.set_xticks(xt, labels = [])
        if i // 2 == 3:
            ax.set_xlabel(
                "Time of day (h)\n"
                "Weekday   Saturday   Sunday",
                labelpad = 1
            )
            ax.set_xticks(xt, labels = xt)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")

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
    plt.rc("font", family = "Arial")
    plt.rc('font', size = 8)

    # main function
    main(config, args)
