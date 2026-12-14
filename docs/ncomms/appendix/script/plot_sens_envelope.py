# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Plot median and interquartile envelope sensitivity of EUF across twelve cities.
"""

import os
import argparse
import configparser
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

# envelope parameters and perturbation colours
PARAMETERS = [
    "U-wall", "U-roof", "U-win", "SA-wall", "SA-roof", "SHGC", "WWR",
    "ACH50",
]
COLORS = ["#326EA6", "#DE8848"]


# ----------------------------------------------------------------------- #
# read the exported responses and save the paper figure
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    variation = args.variation
    if not 0 < variation < 1:
        raise ValueError("Variation must be in (0, 1).")
    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "sens_envelope")
    os.makedirs(fp_dmp, exist_ok = True)

    # preserve the manuscript's city order
    cities = pd.read_csv(fp_cit)
    if len(cities) != 12:
        raise ValueError("The 3 x 4 figure requires twelve cities.")
    data = [load_city(config, city, variation) for city in cities.city_ascii]

    # save the high-resolution figure
    fig = plot_cities(cities, data, variation)
    fig.savefig(fp_out + ".png", dpi = 600)
    plt.close(fig)
    print(f"Figure exported to {fp_out}.png")


# ----------------------------------------------------------------------- #
# load a city's complete plotting table
def load_city(config, city, variation = 0.05):

    # set the paths
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(fp_dir, "decoration", "tabular",
                          "evaluate_envelope.csv")

    # leave an explicit placeholder when the export is unavailable
    if not os.path.isfile(fp_csv):
        print(f"{city}: sensitivity data unavailable; using placeholder.")
        return
    df = pd.read_csv(fp_csv)

    # check every use, parameter and perturbation
    keys = ["use_type", "parameter", "level"]
    columns = ["n_eras", "parameter_change_pct", "EUF_median_pct",
               "EUF_p25_pct", "EUF_p75_pct"]
    if not set(["city"] + keys + columns).issubset(df.columns):
        raise ValueError(
            f"{city}: regenerate evaluate_envelope.csv with evaluate_envelope.py "
            "to obtain the median, quartiles, and perturbation size."
        )
    df = df.set_index(keys)
    expected = pd.MultiIndex.from_product([
        ["residential", "business"], PARAMETERS, ["low", "high"],
    ], names = keys)
    if (not df.index.is_unique or set(df.index) != set(expected)
            or not df.city.eq(city).all() or not df.n_eras.eq(8).all()
            or not np.isfinite(df[columns]).all().all()):
        raise ValueError(f"{city}: invalid sensitivity export.")

    # verify that the plotted data match the perturbation legend
    variation_pct = variation * 100
    low = df.index.get_level_values("level") == "low"
    changes = np.where(low, -variation_pct, variation_pct)
    if not np.allclose(df.parameter_change_pct, changes, rtol = 0, atol = 1e-8):
        raise ValueError(f"{city}: expected perturbations of +/-{variation_pct:g}%.")

    if ((df.EUF_p25_pct > df.EUF_median_pct).any()
            or (df.EUF_median_pct > df.EUF_p75_pct).any()):
        raise ValueError(f"{city}: expected P25 <= median <= P75.")
    return df


# ----------------------------------------------------------------------- #
# assemble twelve city groups with two panels each
def plot_cities(cities, data, variation = 0.05):

    # size the figure at its intended printed dimensions
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    })
    # Use the space freed by shorter captions at the same manuscript width.
    fig = plt.figure(figsize = (159 / 25.4, 206 / 25.4),
                     facecolor = "white", constrained_layout = True)
    fig.get_layout_engine().set(w_pad = .015, h_pad = .015,
                                wspace = .03, hspace = .04)
    plots, footer = fig.subfigures(2, 1, height_ratios = [1, .055])
    groups = plots.subfigures(3, 4)

    # share horizontal scales within each city
    for i, (city, rows) in enumerate(zip(cities.itertuples(), data)):
        group = groups.flat[i]
        group.suptitle(f"({chr(97 + i)}) {city.city}", fontsize = 8,
                       fontweight = "bold")
        axes = group.subplots(2, 1, sharex = True)
        limit = get_limit(rows) if rows is not None else 1
        for ax, use in zip(axes, ["residential", "business"]):
            plot_use(ax, rows, use, limit)

    # explain the common axis and perturbation colours once
    footer.text(.5, .78, "Median relative change in load flexibility (%)", 
                ha = "center", va = "center", fontsize = 7.5)
    variation_pct = variation * 100
    handles = [Patch(facecolor = color, label = label)
               for color, label in zip(
                   COLORS, [f"-{variation_pct:g}%", f"+{variation_pct:g}%"]
               )]
    handles.append(Line2D([], [], color = "#596675", linewidth = .5,
                          marker = "|", markersize = 4,
                          label = "Interquartile range (P25-P75)"))
    footer.legend(handles = handles, loc = "lower center", ncol = 3,
                  frameon = False, borderaxespad = 0,
                  bbox_to_anchor = (.5, .05))
    return fig


# ----------------------------------------------------------------------- #
# choose a symmetric scale covering both uses' plotted intervals
def get_limit(rows):

    peak = rows[["EUF_p25_pct", "EUF_p75_pct"]].abs().max().max()
    return MaxNLocator(nbins = 3).tick_values(0, (peak or 1) * 1.05)[-1]


# ----------------------------------------------------------------------- #
# draw one use type's ranked responses or an unavailable-data panel
def plot_use(ax, rows, use, limit):

    # label the use type even when no result has been exported
    label = {"residential": "Residential", "business": "Commercial"}[use]
    ax.set_title(label, loc = "left", fontsize = 7, pad = 2)
    if rows is None:
        ax.text(.5, .5, "Data unavailable", ha = "center", va = "center",
                color = "0.5", transform = ax.transAxes)
        ax.set_axis_off()
        return

    # rank parameters by their largest absolute median across the two perturbations
    rows = rows.xs(use, level = "use_type")
    medians = rows.EUF_median_pct.unstack("level").reindex(PARAMETERS)
    order = medians.abs().max(axis = 1).sort_values(
        ascending = False, kind = "stable"
    ).index
    y = np.arange(len(order))

    # plot signed medians and their asymmetric interquartile intervals
    # Thicker paired bars use the extra vertical space without overlapping.
    for side, offset, color in zip(["low", "high"], [-.22, .22], COLORS):
        selected = rows.xs(side, level = "level").loc[order]
        values = selected.EUF_median_pct.to_numpy()
        errors = np.vstack([
            values - selected.EUF_p25_pct.to_numpy(),
            selected.EUF_p75_pct.to_numpy() - values,
        ])
        ax.barh(y + offset, values, height = .38, color = color,
                zorder = 3)
        ax.errorbar(values, y + offset, xerr = errors, fmt = "none",
                    ecolor = "#596675", elinewidth = .45, capsize = 1.2,
                    capthick = .45, zorder = 4)

    # keep only the scale, parameter labels and a light reference grid
    ax.set_yticks(y, order)
    ax.set_ylim(len(order) - .5, -.5)
    ax.set_xlim(-limit, limit)
    ax.set_xticks([-limit, 0, limit])
    ax.set_xticks(np.array([-.75, -.5, -.25, .25, .5, .75]) * limit,
                  minor = True)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.tick_params(axis = "y", labelsize = 6, length = 0, pad = 2)
    ax.tick_params(axis = "x", length = 2, pad = 1)
    ax.tick_params(axis = "x", which = "minor", length = 0)
    ax.set_axisbelow(True)
    ax.grid(axis = "x", color = "0.9", linewidth = .4)
    ax.grid(axis = "x", which = "minor", color = "0.93", linewidth = .35)
    ax.axvline(0, color = "0.4", linewidth = .5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("0.7")
    ax.spines["bottom"].set_linewidth(.45)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    parser.add_argument("--variation", type = float, default = 0.05,
                        help = "relative perturbation as a fraction (0.05 for +/-5%%)")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration and arguments
    config = configparser.ConfigParser()
    config.read("config.ini")
    args = parse_option(config)

    # main function
    main(config, args)
