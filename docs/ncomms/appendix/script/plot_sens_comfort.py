# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Plot HVAC configurations and efficiency sensitivity across twelve cities.
"""

import os
import argparse
import configparser
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

# column order, equipment labels and colours
USES = ["residential", "business"]
SCENARIOS = ["no_hvac", "heating_only", "heating_cooling"]
LABELS = {(0, 0): "N/A", (1, 0): "H", (0, 1): "C", (1, 1): "H+C"}
COLORS = {"heating": "#FF9896", "cooling": "#AEC7E8"}
INK = {"heating": "#AD3835", "cooling": "#245B94"}
WHISKER_STYLE = {"fmt": "none", "elinewidth": .6, "capsize": 1.2, "capthick": .6}


# ----------------------------------------------------------------------- #
# read the exported responses and save the paper figure
def main(config, args):

    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "sens_comfort.png")
    os.makedirs(fp_dmp, exist_ok = True)

    # preserve the manuscript's city order
    cities = pd.read_csv(fp_cit)
    if len(cities) != 12:
        raise ValueError("The 4 x 3 figure requires twelve cities.")
    data = [load_city(config, city) for city in cities.city_ascii]

    # trim the bottom whitespace and keep half the legend's padding
    fig = plot_cities(cities, data)
    dpi = 600
    legend = fig.subfigs[-1].legends[0]
    legend_bottom = legend.get_bbox_to_anchor().y0 / fig.dpi
    legend_padding = legend.borderpad * legend.prop.get_size_in_points() / 72
    export_bounds = fig.bbox_inches.frozen()
    export_bounds.y0 = round((legend_bottom + legend_padding / 2) * dpi) / dpi
    fig.savefig(fp_out, dpi = dpi, bbox_inches = export_bounds)
    plt.close(fig)
    print(f"Figure exported to {fp_out}")


# ----------------------------------------------------------------------- #
# load a city's plotting table
def load_city(config, city):

    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(fp_dir, "decoration", "tabular", "evaluate_comfort.csv")
    if not os.path.isfile(fp_csv):
        print(f"{city}: comfort data unavailable; using placeholder.")
        return
    return pd.read_csv(fp_csv)


# ----------------------------------------------------------------------- #
# assemble twelve city panels and the common legend
def plot_cities(cities, data):

    # size the figure at its intended printed dimensions
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 7, "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    })
    fig = plt.figure(figsize = (159 / 25.4, 206 / 25.4),
                     facecolor = "white", constrained_layout = True)
    fig.get_layout_engine().set(w_pad = .025, h_pad = .02,
                                wspace = .03, hspace = .04)
    plots, footer = fig.subfigures(2, 1, height_ratios = [1, .065])
    groups = plots.subfigures(4, 3, hspace = .10)

    # keep each city's bars and contribution table aligned
    for i, (city, rows) in enumerate(zip(cities.itertuples(), data)):
        group = groups.flat[i]
        group.suptitle(f"({chr(97 + i)}) {city.city}", fontsize = 8,
                       fontweight = "bold")
        plot_city(group.subplots(), rows)

    plot_legend(footer, data)
    return fig


# ----------------------------------------------------------------------- #
# draw the baseline contributions and efficiency ranges for one city
def plot_city(ax, rows):

    if rows is None:
        ax.text(.5, .5, "Data unavailable", ha = "center", va = "center",
                color = "0.5", transform = ax.transAxes)
        ax.set_axis_off()
        return

    # order the three equipment configurations within each building use
    rows = rows.set_index(["use_type", "scenario", "parameter", "level"])
    keys = [(use, scenario) for use in USES for scenario in SCENARIOS]
    baseline = rows.xs(("baseline", "baseline"), level = ["parameter", "level"]).loc[keys]
    x = np.arange(len(keys)) + .5
    stack = np.zeros(len(keys))
    for name, color in COLORS.items():
        values = baseline[name + "_EUF_pp"].to_numpy()
        ax.bar(x, values, width = .61, bottom = stack, color = color,
               edgecolor = "white", linewidth = .25, zorder = 2)
        stack += values

    # mark zero stacks and label the equipment available in the prototype
    empty = np.isclose(stack, 0)
    ax.plot(x[empty], stack[empty], linestyle = "none", marker = "_",
            markersize = 3.5, color = "0.25", clip_on = False, zorder = 4)
    labels = []
    for position, (use, scenario) in zip(x, keys):
        base = baseline.loc[(use, scenario)]
        labels.append(LABELS[base.heating_on, base.cooling_on])
        for name, offset in [("heating", -.15), ("cooling", .15)]:
            if base[name + "_on"]:
                low = rows.loc[(use, scenario, name, "low"), "EUF_pct"]
                high = rows.loc[(use, scenario, name, "high"), "EUF_pct"]
                ax.errorbar(position + offset, (low + high) / 2,
                            yerr = abs(high - low) / 2, ecolor = INK[name],
                            zorder = 4, **WHISKER_STYLE)

    # keep only the scale, equipment labels and a light reference grid
    ax.set(xlim = (0, len(keys)), ylim = (0, max(1, rows.EUF_pct.max() * 1.08)))
    ax.set_xticks(x, labels)
    ax.tick_params(axis = "x", labeltop = True, labelbottom = False,
                   length = 0, pad = 1, labelsize = 6.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins = 3, min_n_ticks = 3))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.tick_params(axis = "y", length = 2, pad = 1, labelsize = 6.5)
    ax.set_axisbelow(True)
    ax.grid(axis = "y", color = "0.9", linewidth = .4)
    ax.axvline(3, color = "0.7", linewidth = .45, linestyle = "--")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("0.7")
    ax.spines["bottom"].set_linewidth(.45)
    plot_table(ax, baseline)


# ----------------------------------------------------------------------- #
# align the baseline percentages with their bars
def plot_table(ax, baseline):

    for x, label in [(.25, "Residential"), (.75, "Commercial")]:
        ax.text(x, -.04, label, ha = "center", va = "top", fontsize = 6.5,
                fontweight = "bold", transform = ax.transAxes)
    values = []
    for name in COLORS:
        values.append([f"{value:.2f}" if pd.notna(efficiency) else "–"
                       for value, efficiency in zip(baseline[name + "_EUF_pp"],
                                                    baseline[name + "_efficiency"])])
    table = ax.table(cellText = values, rowLabels = ["Heat", "Cool"],
                     rowColours = list(COLORS.values()), cellLoc = "center",
                     bbox = [0, -.45, 1, .29])
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    for cell in table.get_celld().values():
        cell.set_edgecolor("0.75")
        cell.set_linewidth(.35)


# ----------------------------------------------------------------------- #
# explain the shared scale, equipment colours and efficiency ranges
def plot_legend(footer, data):

    ax = footer.subplots()
    ax.set_axis_off()
    handles = [Patch(facecolor = color, label = name.title() + " + auxiliaries")
               for name, color in COLORS.items()]
    available = [rows for rows in data if rows is not None]
    if available:
        rows = pd.concat(available, ignore_index = True)
        changes = rows.loc[rows.parameter != "baseline", "parameter_change_pct"].abs()
        if not changes.empty:
            pct = changes.iloc[0]
            if not 0 < pct < 100 or not np.allclose(changes, pct, rtol = 1e-12, atol = 0):
                raise ValueError("The shared legend requires one efficiency perturbation size.")
            # A NaN point creates the legend caps without drawing in the footer.
            for name in COLORS:
                handles.append(ax.errorbar(
                    np.nan, np.nan, yerr = 1, ecolor = INK[name],
                    label = f"{name.title()} efficiency ±{pct:g}%", **WHISKER_STYLE))

    footer.text(.5, .78, "Load flexibility (%)", ha = "center", va = "center",
                fontsize = 7.5)
    footer.legend(handles = handles, loc = "lower center", ncol = len(handles),
                  frameon = False, borderaxespad = 0, bbox_to_anchor = (.5, .25))


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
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
