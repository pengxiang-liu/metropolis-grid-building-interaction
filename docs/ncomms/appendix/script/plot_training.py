# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots the validation history of the city-specific models.
"""

import os
import configparser
import argparse
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm
from matplotlib.ticker import FormatStrFormatter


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
    
    # process the city data
    logs = {}
    for task in ["cy", "ut", "ht", "es"]:
        fp = os.path.join(fp_tab, f"annotate_log_{task}.xlsx")
        logs[task] = pd.read_excel(fp, sheet_name = None) if os.path.isfile(fp) else {}

    # draw all cities on the same figure
    fig = plt.figure(figsize = (8.5, 10), constrained_layout = True)
    panels = fig.subfigures(2, 6)
    for i, city in enumerate(tqdm(pd.read_csv(fp_cit)["city_ascii"])):
        panel = panels.flat[i]
        title = city.replace("_", " ")
        panel.suptitle(f"({chr(97 + i)}) {title}", fontsize = 10,
                       fontweight = "bold")
        plot_city(panel, city, logs)

    fig.savefig(os.path.join(fp_dmp, "training_log.png"), dpi = 300)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# draw the training curves for one city
def plot_city(panel, city, logs):

    # use a placeholder when any task is missing
    if any(city not in sheets or sheets[city].empty for sheets in logs.values()):
        panel.text(0.5, 0.5, "Data unavailable", ha = "center", va = "center",
                   fontsize = 8, color = "gray")
        return

    tasks = [
        ("cy", "macro_f1", "Construction Year", "Macro-F1", "#8FA2CD"),
        ("ut", "macro_f1", "Use Type", "Macro-F1", "#CC976B"),
        ("ht", "MAE", "Height", "MAE (m)", "#E07F86"),
        ("es", "es_MAE", "Energy Usage", "MAE (kWh/m2/year)", "#F8BC7E"),
    ]
    axs = panel.subplots(4, 1, sharex = True)
    for ax, (task, field, title, label, color) in zip(axs, tasks):
        data = logs[task][city]
        x = data["epoch"]
        y = data[field].cummax() if task in ["cy", "ut"] else data[field].cummin()
        ax.plot(x / max(1, x.max()) * 100, y, linewidth = 1.2, color = color)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f" if task == "ht" else "%.2f"))
        ax.tick_params(labelsize = 6)
        ax.set_ylabel(label, fontsize = 7)
        ax.set_title(title, fontsize = 7)
        ax.grid(True, linestyle = ":", linewidth = 0.5)
    axs[-1].set_xticks([0, 50, 100])
    axs[-1].set_xlabel("Training Epochs (%)", fontsize = 7)
    panel.align_ylabels(axs)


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
