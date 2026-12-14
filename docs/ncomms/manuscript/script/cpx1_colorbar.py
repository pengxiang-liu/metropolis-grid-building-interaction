# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the color bar for visualizing the flexibility levels in 
the studied cities.
"""

import os
import configparser
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_cpx = os.path.join(fp_dir, "figure", "cpx1_world")
    fp_dmp = os.path.join(fp_cpx, "colorbar")
    fp_out = os.path.join(fp_dmp, "colorbar.png")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # create figure
    fig, ax = plt.subplots(figsize = (10, 0.5))
    cmap = mpl.cm.viridis
    bounds = [i for i in np.linspace(0, 100, 101)]
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N, extend = "both")
    # add colorbar
    cbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm = norm, cmap = cmap),
        cax = ax, orientation = "horizontal",
        ticks = np.linspace(0, 100, 21)
    )
    cbar.set_label("Flexibility Levels (by Jenks Natural Breaks)", size = 14)
    cbar.ax.tick_params(labelsize = 14)
    cbar.ax.set_xticklabels([f"{int(i / 5)}" for i in np.linspace(0, 100, 21)])
    # save
    plt.savefig(fp_out, dpi = 300, bbox_inches = "tight")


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