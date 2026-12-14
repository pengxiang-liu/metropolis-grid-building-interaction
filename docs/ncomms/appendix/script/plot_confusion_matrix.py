# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots the validation confusion matrices for use type and construction year.
"""

import os
import sys
import configparser
import argparse
import pandas as pd
import matplotlib.pyplot as plt

from io import BytesIO
from PIL import Image, ImageChops


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "confusion_matrix.png")
    os.makedirs(fp_dmp, exist_ok = True)

    # stack both tasks with the same city layout
    cities = pd.read_csv(fp_cit)["city_ascii"]
    fig = plt.figure(figsize = (15, 20), constrained_layout = True)
    panels = fig.subfigures(2, 1)
    tasks = [
        ("ut", "Validation confusion matrices by building use", "PuBuGn"),
        ("cy", "Validation confusion matrices by building construction period", "Oranges")
    ]
    use_key = {}
    for panel, (task, title, cmap) in zip(panels, tasks):
        fp = os.path.join(fp_tab, f"annotate_confusion_{task}.xlsx")
        sheets = pd.read_excel(fp, sheet_name = None, index_col = 0)
        scale = plt.cm.ScalarMappable(norm = plt.Normalize(0, 100), cmap = cmap)
        axs = panel.subplots(3, 4)
        panel.suptitle(title, fontsize = 19, fontweight = "bold")
        for i, city in enumerate(cities):
            ax = axs.flat[i]
            ax.set_title(f"({chr(97 + i)}) {city.replace('_', ' ')}", fontsize = 13)
            ax.set_box_aspect(1)
            if city not in sheets or sheets[city].empty:
                ax.set_axis_off()
                continue
            df = sheets[city]
            years, uses = load_attribute_labels(fp_std, city)
            labels = uses if task == "ut" else years
            if task == "ut":
                use_key.update(uses)
            ax.imshow(df * 100, cmap = scale.cmap, norm = scale.norm,
                      interpolation = "nearest")
            ax.set_xticks(range(len(df.columns)), [labels[k] for k in df.columns],
                          fontfamily = "Arial Narrow" if task == "cy" else "Arial")
            ax.set_yticks(range(len(df.index)), [labels[k] for k in df.index])
            ax.tick_params(labelsize = 10)
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("True class")
        panel.colorbar(scale, ax = axs, label = "Share of true class (%)", shrink = 0.7)
        if task == "ut":
            key = "    ".join(f"{code} = {name.replace('_', ' ')}"
                              for name, code in sorted(use_key.items()))
        else:
            key = "Hist. = earliest construction period in each city. " \
                  "Years are shown with two digits."
        panel.supxlabel(key, fontsize = 12)

    # crop the outer white margin around the rendered panels
    with BytesIO() as buffer:
        fig.savefig(buffer, format = "png", dpi = 300, facecolor = "white")
        image = Image.open(buffer).convert("RGB")
        bounds = ImageChops.invert(image).getbbox()
        image.crop(bounds).save(fp_out, dpi = (300, 300))
    plt.close(fig)


# ----------------------------------------------------------------------- #
# build axis labels in the order of the city's standardized categories
def load_attribute_labels(fp_std, city):

    fp_year = os.path.join(fp_std, "construction_year.csv")
    fp_use = os.path.join(fp_std, "use_type.csv")
    df_year = pd.read_csv(fp_year, dtype = str)
    df_use = pd.read_csv(fp_use, dtype = str)

    years = {}
    known = df_year.loc[df_year[city] != "unknown"]
    for period, group in known.groupby(city, sort = True):
        start, end = group["original"].iloc[[0, -1]]
        if not years:
            label = "Hist."
        elif int(end) - int(start) <= 10:
            label = f"{start[2:]}s"
        else:
            label = f"{start[2:]}-{end[2:]}"
        years[period] = label

    categories = sorted(set(df_use[city]) - {"unknown"})
    uses = {category: category[0].upper() for category in categories}
    return years, uses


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
    plt.rc('font', size = 12)

    # main function
    main(config, args)
