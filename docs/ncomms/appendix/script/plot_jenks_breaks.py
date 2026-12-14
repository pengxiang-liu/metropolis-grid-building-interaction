# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the Jenks Natural Breaks data.
"""

import os
import configparser
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, to_hex


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_xls = os.path.join(fp_tab, "estimate_jenks_breaks.xlsx")
    fp_dmp = os.path.join(fp_dir, "figure")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # sample the Viridis colours used by the main-text colour bar
    cmap = plt.get_cmap("viridis")
    norm = BoundaryNorm(range(101), cmap.N, extend = "both")
    colors = cmap(norm(range(0, 101, 5)))
    colors[0] = cmap.get_under()  # Lower extension at zero.
    data = []
    for color in colors:
        hex_rgb = to_hex(color)[1:].upper()
        data.append([rf"\cellcolor[HTML]{{{hex_rgb}}}"])
    columns = [""]

    # load data
    with pd.ExcelFile(fp_xls) as excel_file:
        sheet_names = excel_file.sheet_names
        for city in sheet_names:
            df = pd.read_excel(fp_xls, sheet_name = city, index_col = 0)
            data[0].append("0.0")
            for i in df.upper_bound.index:
                v = df.upper_bound[i]
                data[i + 1].append(f"{v:.1f}")
            columns.append(city)
    # convert to DataFrame
    df_out = pd.DataFrame(data, columns = columns)

    # print the DataFrame to a LaTeX table
    print(df_out.to_latex(
        index = False, escape = False, column_format = "c" * (len(columns))
    ))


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