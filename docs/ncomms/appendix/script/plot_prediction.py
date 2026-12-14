# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Plot predicted and simulated annual building load and flexibility.
"""

import os
import configparser
import argparse
from io import BytesIO

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageChops
from tqdm import tqdm
from matplotlib.ticker import ScalarFormatter, MaxNLocator


METRICS = {"load": ("Load", "#000080"), "flex": ("Flexibility", "#B22222")}


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_dmp = os.path.join(fp_dir, "figure")
    os.makedirs(fp_dmp, exist_ok = True)

    cities = sorted(pd.read_csv(fp_cit)["city_ascii"])
    predictions = {}
    for metric in METRICS:
        fp = os.path.join(fp_tab, f"estimate_predicted_{metric}.xlsx")
        predictions[metric] = pd.read_excel(fp, sheet_name = cities, index_col = 0)

    fig = plt.figure(figsize = (6.8, 9.5), constrained_layout = True)
    fig.get_layout_engine().set(w_pad = 0.025, h_pad = 0.015, wspace = 0, hspace = 0)
    panels = fig.subfigures((len(cities) + 1) // 2, 2, squeeze = False,
                            wspace = 0.08, hspace = 0.012)
    for i, city in enumerate(tqdm(cities)):
        panel = panels.flat[i]
        title = city.replace("_", " ")
        panel.suptitle(f"({chr(97 + i)}) {title}", fontsize = 8, weight = "bold")
        plot_city(panel, city, predictions)

    # Leave room for axis strokes before trimming the outer white pixels.
    fp_out = os.path.join(fp_dmp, "prediction_error.png")
    with BytesIO() as buffer:
        fig.savefig(buffer, format = "png", dpi = 300, facecolor = "white",
                    bbox_inches = "tight", pad_inches = 0.05)
        with Image.open(buffer) as rendered:
            bounds = ImageChops.invert(rendered.convert("RGB")).getbbox()
            rendered.crop(bounds).save(fp_out, dpi = rendered.info["dpi"])
    plt.close(fig)


# ----------------------------------------------------------------------- #
# draw prediction errors for one city
def plot_city(panel, city, predictions):

    for ax, (metric, (label, color)) in zip(panel.subplots(1, 2), METRICS.items()):
        ax.set_title(label, fontsize = 7, pad = 3, weight = "bold")
        ax.set_aspect("equal", adjustable = "box")
        ax.set_xlabel(f"Predicted {label} (MWh)", fontsize = 6, labelpad = 3)
        ax.set_ylabel(f"Simulated {label} (MWh)", fontsize = 6, labelpad = 1)

        data = predictions[metric][city]
        data = data.loc[(data["pred"] != 0) & (data["real"] != 0)]
        # random sample data points for better visualization
        if len(data) > 500:
            data = data.sample(n = 500, random_state = 42)
        # filter outliers
        x, y = filter_outliers(data, q1 = 0.5, q3 = 99.5)
        # calculate the median error and plot the scatter plot
        x_mid, y_mid = np.percentile(x, [5, 95]), np.percentile(y, [5, 95])
        err = np.median(np.abs(np.subtract(x, y)) / np.maximum(x, y))
        lim = [min(min(x_mid), min(y_mid)) * 0.95,
               max(max(x_mid), max(y_mid)) * 1.05]
        ax.scatter(x, y, s = 2, color = color, alpha = 0.6, linewidths = 0)
        ax.plot(lim, lim, color = "gray", linestyle = "--", linewidth = 0.6)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.text(0.05, 0.9, f"Median error {err:.2%}", fontsize = 6, 
                transform = ax.transAxes)
        ax.tick_params(labelsize = 5, length = 2, pad = 1)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(5))
            axis.set_major_formatter(ScalarFormatter(useMathText = True))
            axis.get_offset_text().set_fontsize(5)
        ax.ticklabel_format(style = "sci", axis = "both", scilimits = (-3, 4))


# ----------------------------------------------------------------------- #
# filter outliers
def filter_outliers(data, q1 = 5, q3 = 95):

    if data.empty:
        return [], []
    x = data["pred"].values
    y = data["real"].values
    vector = [np.sqrt(a ** 2 + b ** 2) for a, b in zip(x, y)]
    lb, ub = np.percentile(vector, [q1, q3])
    x_filtered, y_filtered = [], []
    for a, b, v in zip(x, y, vector):
        if lb <= v <= ub:
            x_filtered.append(a)
            y_filtered.append(b)
    return x_filtered, y_filtered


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
