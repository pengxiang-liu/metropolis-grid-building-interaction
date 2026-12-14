# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot hourly load shifting on each city's warmest summer day."""

import os
import configparser
import argparse
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------- #
# draw the load held over each hourly dispatch interval
def plot_city(ax, df, title):

    hours = np.append(df.index.hour, 24)
    baseline = np.r_[df.baseline_mw, df.baseline_mw.iloc[-1]] / 1000
    flexible = np.r_[df.flexible_mw, df.flexible_mw.iloc[-1]] / 1000
    ax.step(hours, baseline, where = "post", color = "#565656",
            linestyle = "--", linewidth = .9, zorder = 3, label = "Baseline")
    ax.step(hours, flexible, where = "post", color = "#172F49",
            linewidth = 1, label = "Flexible")
    ax.fill_between(hours, baseline, np.maximum(baseline, flexible),
                    step = "post", color = "#ECA078", linewidth = 0,
                    label = "Load increase")
    ax.fill_between(hours, baseline, np.minimum(baseline, flexible),
                    step = "post", color = "#8BBADA", linewidth = 0,
                    label = "Load decrease")

    ax.set_title(title, loc = "left", fontsize = 8, fontweight = "bold")
    ax.set_title(df.index[0].strftime("%d %b"), loc = "right", fontsize = 7)
    ax.set(xlim = (0, 24), xticks = [0, 6, 12, 18, 24])
    ax.tick_params(length = 2, width = .5, pad = 2)
    ax.grid(axis = "y", color = "#DFDFDF", linewidth = .4)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# ----------------------------------------------------------------------- #
# read the city worksheets and export the appendix figure
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular", "optimize_flexibility.xlsx")
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "flexibility.png")
    os.makedirs(fp_dmp, exist_ok = True)

    cities = pd.read_csv(fp_cit)
    data = pd.read_excel(fp_tab, sheet_name = cities.city_ascii.tolist(),
                         index_col = "time", parse_dates = True)

    plt.rcParams.update({"font.family": "Arial", "font.size": 7,
                         "axes.linewidth": .5})
    fig, axes = plt.subplots(4, 3, sharex = True, figsize = (7.2, 7.0))
    for i, city in enumerate(cities.itertuples()):
        ax = axes.flat[i]
        plot_city(ax, data[city.city_ascii], f"({chr(97 + i)}) {city.city}")
        if i % 3 == 0:
            ax.set_ylabel("Load (GW)")
        if i >= 9:
            ax.set_xlabel("Local time (h)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = "upper center", ncol = 4,
               bbox_to_anchor = (.5, -.30), bbox_transform = axes[-1, 1].transAxes,
               frameon = False, borderaxespad = 0, borderpad = 0)
    fig.subplots_adjust(left = .08, right = .985, top = .96, bottom = .065,
                        hspace = .36, wspace = .28)
    fig.savefig(fp_out, dpi = 600, bbox_inches = "tight", pad_inches = 0)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read("config.ini")
    args = parse_option(config)
    main(config, args)
