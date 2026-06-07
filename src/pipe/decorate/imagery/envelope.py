# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots the envelope analysis.
"""

import os
import configparser
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker


# ----------------------------------------------------------------------- #
# plot the curve for envelope analysis
def plot_envelope_analysis(config, args):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_res = os.path.join(fp_dir, "evaluation", "envelope", "results")
    fp_dmp = os.path.join(fp_dir, "decoration", "imagery", "envelope")
    fp_out = os.path.join(fp_dmp, "envelope_analysis.png")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # settings
    contents = {
        "Wall U-value": {
            "name": "wall_u", 
            "color": ["#9467bd", "#1f77b4", "#A2C8E2"]
        }, 
        "Roof U-value": {
            "name": "roof_u", 
            "color": ["#9467bd", "#1f77b4", "#A2C8E2"]
        }, 
        "Window U-value": {
            "name": "window_u", 
            "color": ["#9467bd", "#1f77b4", "#A2C8E2"]
        }, 
        "Window SHGC": {
            "name": "window_shgc", 
            "color": ["#9467bd", "#1f77b4", "#A2C8E2"]
        },
        "COP for Heating": {
            "name": "heating_cop", 
            "color": ["#9467bd", "#1f77b4", "#A2C8E2"]
        }, 
        "COP for Cooling": {
            "name": "cooling_cop", 
            "color": ["#9467bd", "#1f77b4", "#A2C8E2"]
        },
    }

    fig = plt.figure(figsize = (6.5, 4.2))
    gs = gridspec.GridSpec(2, 3, figure = fig, hspace = 0.4, wspace = 0.3)
    for i, (k, v) in enumerate(contents.items()):
        # read the data
        fp = os.path.join(fp_res, f"{v["name"]}.csv")
        df = pd.read_csv(fp, index_col = 0)
        # convert to kWh/m²
        df = df * 1000.0
        # grid spec for the subplot
        sub_gs = gs[i % 2, i // 2].subgridspec(3, 1)

        # plot the curves
        ax0 = fig.add_subplot(sub_gs[:2, 0])
        x = np.arange(len(df))
        if k == "Window SHGC" and city not in ["Hong_Kong", "Singapore"]:
            df = df.iloc[::-1]
        # ax0.fill_between(x, df[preferences[0]].values, df[preferences[1]].values,
        #                  color = "#1f77b4", alpha = 0.35)
        # ax0.fill_between(x, df[preferences[0]].values, df[preferences[2]].values,
        #                  color = "#A2C8E2", alpha = 0.35)
        for n, mode in enumerate(preferences):
            marker = ["o", "s", "^"][n]
            y = df[mode].values
            ax0.scatter(x, y, label = mode, c = v["color"][n], s = 10, marker = marker)
            ax0.plot(x, y, linewidth = 1.5, c = v["color"][n], alpha = 0.7)
        y_min = np.min(df[preferences].values)
        y_max = np.max(df[preferences].values)
        ax0.set_ylim([y_min - (y_max - y_min) * 0.2, y_max + (y_max - y_min) * 0.2])
        # ax0.grid(True, linestyle = "--")
        ax0.set_title(k, fontsize = 10)
        ax0.set_xticks([0, (len(df) - 1) / 2, len(df) - 1])
        ax0.set_xticklabels([])
        if i // 2 == 0:
            ax0.set_ylabel("Energy-use Intensity\n(kWh/m²)", fontsize = 8)
        # grid
        ax0.grid(True, linestyle = "--", alpha = 0.5)
        
        # bar-chart for the differences
        ax1 = fig.add_subplot(sub_gs[2:, 0])
        x = np.arange(len(df))
        y = df[preferences[2]].values - df[preferences[1]].values
        ax1.bar(x, y, color = "#d62728", width = 0.5, alpha = 0.8)
        y_min = np.min(y)
        y_max = np.max(y)
        ax1.set_ylim([y_min - (y_max - y_min) * 0.2, y_max + (y_max - y_min) * 0.2])
        ax1.set_xticks([0, (len(df) - 1) / 2, len(df) - 1])
        ax1.set_xticklabels([
            f"old\n({df.index[0]})", r"$\longrightarrow$", f"new\n({df.index[-1]})"
        ])
        ax1.yaxis.set_major_formatter(
            mticker.FormatStrFormatter('%.1f')
        )
        if i // 2 == 0:
            ax1.set_ylabel("Flexibility\n(kWh/m²)", fontsize = 8)
        # grid
        ax1.grid(True, linestyle = "--", alpha = 0.5)
        
        # align the y-labels
        fig.align_ylabels([ax0, ax1])
    
    # legend
    # handles, labels = ax0.get_legend_handles_labels()
    # fig.legend(handles, labels, loc = "lower center", ncol = len(preferences),
    #            bbox_to_anchor = (0.5, -0.04), 
    #            frameon = True, fontsize = 8)
    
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
    plot_envelope_analysis(config, args)