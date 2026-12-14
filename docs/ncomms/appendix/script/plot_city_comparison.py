# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script compares the population and GDP of cities from Wikipedia.
"""

import os
import configparser
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from tqdm import tqdm
from matplotlib.transforms import Bbox


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_src = os.path.join(config.get("path", ".tmp"), "download",
                          "wikipedia", "cities_by_GDP", "extracted")
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "city_comparison.png")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # get the selected cities
    df_cit = pd.read_csv(fp_cit)
    select = dict(zip(df_cit["city_ascii"].str.replace("_", " "),
                      df_cit["city"]))
    # load the city data
    cities = []
    for f in tqdm(sorted(os.listdir(fp_src))):
        if not f.endswith(".json"):
            continue
        with open(os.path.join(fp_src, f), "r", encoding = "utf-8") as fp:
            city = json.load(fp)
        city["label"] = next(
            (name for key, name in select.items() if key in city["city"]),
            None
        )
        cities.append(city)
    df = pd.DataFrame(cities)
    # filter the background cities and retain all selected cities
    pick = df["label"].notna()
    show = (~pick & (df["ppl"] > args.thresh_ppl)
            & (df["gdp"] > args.thresh_gdp))

    # plot the population and GDP
    fig, ax = plt.subplots(figsize = (8, 6))
    ax.scatter(df.loc[pick, "ppl"] / 1e6, df.loc[pick, "gdp"],
               s = 64, color = "#c44e52", edgecolors = "white",
               linewidths = 0.6, zorder = 3,
               label = f"Selected metropolises (n = {pick.sum()})")
    ax.scatter(df.loc[show, "ppl"] / 1e6, df.loc[show, "gdp"],
               s = 18, color = "0.6", alpha = 0.5, linewidths = 0,
               label = f"Other global cities (pop. > {args.thresh_ppl / 1e6:g}M, "
                       f"GDP > ${args.thresh_gdp:g}B)")
    # set the axes and legend
    ax.set_xlabel("Population (million)", fontsize = 8.5)
    ax.set_ylabel("GDP (billion USD)", fontsize = 8.5)
    ax.tick_params(labelsize = 7.5)
    ax.set_xlim(left = 0)
    ax.set_ylim(bottom = 0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(alpha = 0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc = "lower center", ncol = 2, fontsize = 9, handletextpad = 0.4)
    fig.tight_layout(rect = (0, 0.05, 1, 1))

    # place labels inside the axes without covering selected cities
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = renderer.points_to_pixels(1)
    bounds = ax.get_window_extent(renderer).padded(-2 * pad)
    xy = list(zip(df.loc[pick, "ppl"] / 1e6, df.loc[pick, "gdp"]))
    boxes = [Bbox.from_bounds(x - 5 * pad, y - 5 * pad, 10 * pad, 10 * pad)
             for x, y in ax.transData.transform(xy)]
    offsets = [(dx * d, dy * d) for d in [7, 14, 21]
               for dx, dy in [(1, 1), (-1, 1), (1, -1), (-1, -1),
                              (0, 1), (0, -1), (1, 0), (-1, 0)]]
    for name, point in zip(df.loc[pick, "label"], xy):
        label = ax.annotate(name, point, xytext = (0, 0),
                            textcoords = "offset points", fontsize = 9,
                            bbox = dict(facecolor = "white", edgecolor = "none",
                                        alpha = 0.85, pad = 0.3))
        for dx, dy in offsets:
            label.set_position((dx, dy))
            label.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
            label.set_va("bottom" if dy > 0 else "top" if dy < 0 else "center")
            box = label.get_window_extent(renderer).padded(pad)
            if (bounds.contains(*box.p0) and bounds.contains(*box.p1)
                    and not any(box.overlaps(b) for b in boxes)):
                break
        boxes.append(box)
        if max(abs(dx), abs(dy)) > 7:
            ax.annotate("", point, xytext = (dx, dy),
                        textcoords = "offset points",
                        arrowprops = dict(arrowstyle = "-", color = "0.5",
                                          lw = 0.5, shrinkB = 5))
    # export the figure
    fig.savefig(fp_out, dpi = 300)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    parser.add_argument("--thresh_ppl", type = int, default = 500_000,
                        help = "Threshold of population")
    parser.add_argument("--thresh_gdp", type = float, default = 50,
                        help = "Threshold of GDP (billion USD)")
    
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
