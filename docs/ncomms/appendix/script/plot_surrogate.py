# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Compare active RC models' validation load errors across twelve cities."""

import os
import argparse
import configparser
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator, StrMethodFormatter

MODELS = ["1R1C", "2R1C", "3R1C", "2R2C"]
COLORS = {"heating": "#FF9896", "cooling": "#AEC7E8"}
INK = {"heating": "#AD3835", "cooling": "#245B94"}


# ----------------------------------------------------------------------- #
# read the workbook and save the manuscript figure
def main(config, args):

    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_xls = os.path.join(fp_dir, "data", "tabular", "estimate_surrogate.xlsx")
    fp_dmp = os.path.join(fp_dir, "figure")
    os.makedirs(fp_dmp, exist_ok = True)

    # load the results and draw the figure
    cities = pd.read_csv(fp_cit)
    sheets = pd.read_excel(fp_xls, sheet_name = cities.city_ascii.tolist(),
                           index_col = 0)
    data = [df.loc[df.valid] for df in sheets.values()]
    fig = plot_cities(cities, data)

    fp_out = os.path.join(fp_dmp, "surrogate.png")
    fig.savefig(fp_out, dpi = 600, bbox_inches = "tight", pad_inches = .02)
    plt.close(fig)
    print(f"Figure exported to {fp_out}")


# ----------------------------------------------------------------------- #
# use the same zero-preserving scale and model order in every city
def plot_cities(cities, data):

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 6.5, "axes.linewidth": .5,
        "axes.unicode_minus": False,
    })
    fig, axes = plt.subplots(4, 3, sharey = True,
                             figsize = (159 / 25.4, 190 / 25.4),
                             facecolor = "white")
    upper = max(df["CVRMSE(%)"].max() for df in data) * 1.25
    for i, (ax, city, df) in enumerate(zip(axes.flat, cities.itertuples(), data)):
        plot_city(ax, df, f"({chr(97 + i)}) {city.city}")
        ax.set_yscale("symlog", linthresh = 1, linscale = 1)
        ax.set_ylim(0, upper)
        ax.set_yticks([0, 1, 10, 100])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        if i % 3 == 0:
            ax.set_ylabel("GRID CVRMSE (%)", labelpad = 3)
    handles = [Patch(facecolor = COLORS[mode], edgecolor = INK[mode],
                     linewidth = .6, label = mode.capitalize())
               for mode in COLORS]
    handles.append(Patch(facecolor = "#F1EEE5", edgecolor = "none",
                         label = "Selected: 2R1C"))
    fig.legend(handles = handles, loc = "lower center", ncol = 3,
               bbox_to_anchor = (.5, .04), frameon = False,
               handlelength = 1.3, columnspacing = 1.5)
    fig.subplots_adjust(left = .095, right = .985, bottom = .09,
                        top = .925, wspace = .16, hspace = .55)
    return fig


# ----------------------------------------------------------------------- #
# draw each model's own valid sample, retaining outliers and empty groups
def plot_city(ax, df, title):

    ax.axvspan(.55, 1.45, color = "#F1EEE5", zorder = 0)
    for i, model in enumerate(MODELS):
        for mode, offset in [("heating", -.18), ("cooling", .18)]:
            values = df.loc[
                df.model.eq(model) & df["mode"].eq(mode), "CVRMSE(%)"
            ].to_numpy()
            x, n = i + offset, len(values)
            color = INK[mode]
            width = 1 if model == "2R1C" else .55
            ax.text(x, 1.025, str(n), transform = ax.get_xaxis_transform(),
                    ha = "center", va = "bottom", color = color,
                    fontsize = 5.5)
            if n == 0:
                ax.text(x, .035, "N/A", transform = ax.get_xaxis_transform(),
                        ha = "center", va = "bottom", color = color,
                        fontsize = 4.5, rotation = 90)
            elif n == 1:
                ax.hlines(values[0], x - .12, x + .12,
                          color = color, linewidth = width)
            else:
                # Matplotlib computes box statistics before axis transforms.
                ax.boxplot(
                    [values], positions = [x], widths = .27, whis = 1.5,
                    patch_artist = True, manage_ticks = False,
                    boxprops = dict(facecolor = COLORS[mode],
                                    edgecolor = color, linewidth = width),
                    medianprops = dict(color = color, linewidth = width),
                    whiskerprops = dict(color = color, linewidth = width),
                    capprops = dict(color = color, linewidth = width),
                    flierprops = dict(marker = "o", markersize = 1.6,
                                      markerfacecolor = "none",
                                      markeredgecolor = color,
                                      markeredgewidth = .35),
                )
    ax.set_title(title, loc = "left", fontsize = 7.5,
                 fontweight = "bold", pad = 14)
    ax.set(xlim = (-.55, 3.55), xticks = range(4), xticklabels = MODELS)
    ax.get_xticklabels()[1].set_fontweight("bold")
    ax.tick_params(length = 2, width = .5, pad = 2, labelsize = 6)
    ax.grid(axis = "y", color = "#E0E0E0", linewidth = .35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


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
    plt.rc('font', size = 10)

    # main function
    main(config, args)
