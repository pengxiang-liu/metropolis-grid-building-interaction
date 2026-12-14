# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the temporal distribution of flexibility resources for 
the studied cities.
"""

import os
import configparser
import argparse
import calendar
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator, PercentFormatter
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_xls = os.path.join(fp_tab, "estimate_flex_monthly_share.xlsx")
    fp_cpx = os.path.join(fp_dir, "figure", "cpx1_world")
    fp_dmp = os.path.join(fp_cpx, "flex_temporal")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # load data
    with pd.ExcelFile(fp_xls) as excel_file:
        sheet_names = excel_file.sheet_names
        for city in tqdm(sheet_names):
            df = excel_file.parse(city, index_col = "month")
            fp = os.path.join(fp_dmp, f"{city}.png")
            plot(df, fp)


# ----------------------------------------------------------------------- #
# plot the data
def plot(df, fp):

    fig, ax = plt.subplots(
        figsize = (2.6, 2.6), subplot_kw = dict(polar = True)
    )
    months = [calendar.month_abbr[i] for i in range(1, 13)]
    theta = np.linspace(0, 2 * np.pi, len(months), endpoint = False)
    shares = df["share"].reindex(range(1, 13)).dropna()
    if not shares.empty:
        width = 2 * np.pi / len(months) * 0.8
        colors = plt.cm.viridis(Normalize()(shares) * 0.95)
        ax.bar(theta[shares.index - 1], shares, width = width, color = colors,
               alpha = 0.75)
        ax.yaxis.set_major_locator(MaxNLocator(nbins = 4))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax = 1, decimals = 0))
    else:
        ax.set_yticks([])
        ax.text(0.5, 0.5, "Share unavailable", transform = ax.transAxes,
                ha = "center", va = "center")
    # set labels
    ax.set_xticks(theta)
    ax.set_xticklabels(months, fontsize = 14)
    # add text in the center
    city = fp.split(os.sep)[-1].split(".")[0].replace("_", " ")
    ax.text(0.5, 0.8, city, transform = ax.transAxes,
            horizontalalignment = "center", verticalalignment = "center",
            fontsize = 14, color = "#174E55", weight = "bold",
            path_effects = [withStroke(linewidth = 1.5, foreground = "white")])

    # save the figure
    fig.tight_layout()
    fig.savefig(fp, bbox_inches = "tight", pad_inches = 0, dpi = 300)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "manuscript",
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
