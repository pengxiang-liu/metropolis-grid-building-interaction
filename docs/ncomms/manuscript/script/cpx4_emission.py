# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot mean emissions by fuel across scenarios."""

import os
import configparser
import argparse
from io import BytesIO

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageChops

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


STYLE = {
    "font.family": "Arial", "font.size": 10.5, "axes.labelsize": 12,
    "axes.linewidth": 0.7, "legend.fontsize": 12,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
}

# Fuel colors adapted from NREL, Operating Reserves in ReEDS, slide 20.
SOURCE_COLORS = {
    "grid": "#A7B4C2", "coal": "#38383C", "gas": "#8255A4",
    "waste": "#C97098", "oil": "#9A592D", "hydro": "#087B75",
    "nuclear": "#AF343D", "biomass": "#709A3F",
}
CASES = [(3, "baseline"), (3, "flexible"),
         (5, "baseline"), (5, "flexible")]


# ----------------------------------------------------------------------- #
# main function
@plt.rc_context(STYLE)
def main(config, args):

    # get the arguments
    dpi = args.dpi
    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), "ncomms",
                          "manuscript")
    fp_tab = os.path.join(fp_dir, "data", "tabular",
                          "optimize_emission.xlsx")
    fp_cpx = os.path.join(fp_dir, "figure", "cpx4_interaction")
    fp_dmp = os.path.join(fp_cpx, "emission")
    fp_out = os.path.join(fp_dmp, "emission.png")
    os.makedirs(fp_dmp, exist_ok = True)

    # load the city summaries
    cities = pd.read_csv(fp_cit)["city_ascii"]
    sheets = pd.read_excel(fp_tab, sheet_name = None)

    # create the city panels
    fig, axes = plt.subplots(6, 2, figsize = (7.6, 13.2))
    heading_height = 0.019
    fig.subplots_adjust(
        left = 0.077, right = 0.997, bottom = 0.062,
        top = 1 - heading_height, wspace = 0.34, hspace = 0.55
    )
    visible = set()
    for i, (city, ax) in enumerate(zip(cities, axes.flat)):
        bounds = ax.get_position()
        left = bounds.x0 - 0.73 / fig.get_figwidth()
        top = bounds.y1 + heading_height
        title = dict(va = "top", fontsize = 14, fontweight = "bold")
        fig.text(left, top, f"b{i + 1}", **title)
        fig.text(left + 0.43 / fig.get_figwidth(), top,
                 city.replace("_", " "), **title)

        if city not in sheets:
            ax.axis("off")
            continue
        data, sd = summarize_city(sheets[city])
        visible.update(plot_emissions(ax, data, sd))

    # add the fuels present in the displayed cases
    handles = []
    for fuel, color in SOURCE_COLORS.items():
        if fuel in visible:
            label = "Grid imports" if fuel == "grid" else fuel.capitalize()
            handles.append(Patch(facecolor = color, label = label))
    fig.legend(handles = handles, loc = "lower center", ncol = 4,
               frameon = False, bbox_to_anchor = (0.5, 0),
               borderaxespad = 0, borderpad = 0)
    save_panel(fig, fp_out, dpi)


# ----------------------------------------------------------------------- #
# compute mean emissions by fuel and the spread of total emissions
def summarize_city(df):

    levels = ["opr_bench", "vre_scale"]
    fuels = list(SOURCE_COLORS)
    cases = [(mode, scale) for scale, mode in CASES]
    index = pd.MultiIndex.from_tuples(cases, names = levels)
    df = df.set_index(levels).reindex(columns = fuels)
    df = df.loc[np.isfinite(df).all(axis = 1)]

    df = df.assign(total = df.sum(axis = 1))
    groups = df.groupby(level = levels, sort = False)
    data = groups[fuels].mean().reindex(index).to_numpy() / 1e6
    sd = groups["total"].std(ddof = 0).reindex(index).to_numpy() / 1e6
    return data, sd


# ----------------------------------------------------------------------- #
# plot the emission stacks and label each baseline/flexible pair
def plot_emissions(ax, data, sd):

    y = np.array([0, 1, 2.5, 3.5])
    valid = np.isfinite(data).all(axis = 1)
    visible = set()
    if not valid.any():
        ax.axis("off")
        return visible

    left = np.zeros(valid.sum())
    for j, (fuel, color) in enumerate(SOURCE_COLORS.items()):
        width = data[valid, j]
        ax.barh(y[valid], width, left = left,
                height = 0.65, color = color, zorder = 3)
        left += width
        if (width > 0).any():
            visible.add(fuel)
    xmax = max(left.max() * 1.35, 0.01)
    for pos, total, error in zip(y[valid], left, sd[valid]):
        label = f"{total:.1f} ± {error:.1f}"
        ax.text(total + xmax * 0.02, pos, label, va = "center",
                fontsize = 9.5)

    ax.set(xlim = (0, xmax), ylim = (4.2, -0.7), yticks = y,
           yticklabels = [mode[0].upper() for _, mode in CASES],
           xlabel = "Emissions (MtCO$_2$/year)")
    for start in (0, 2):
        scale = CASES[start][0]
        middle_y = y[start:start + 2].mean()
        ax.annotate(
            f"{scale / 5:.0%}\npen.", (0, middle_y),
            xycoords = ax.get_yaxis_transform(), xytext = (-16, 0),
            textcoords = "offset points", ha = "right", va = "center",
            multialignment = "center", fontsize = 9.5, fontweight = "bold"
        )
    ax.xaxis.set_major_locator(MaxNLocator(nbins = 4))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis = "y", length = 0)
    ax.grid(axis = "x", color = "#E2E6EA", linewidth = 0.5)
    ax.set_axisbelow(True)
    return visible


# ----------------------------------------------------------------------- #
# save the panel without white borders
def save_panel(fig, fp_out, dpi):

    with BytesIO() as buffer:
        fig.savefig(buffer, format = "png", dpi = dpi, facecolor = "white",
                    bbox_inches = "tight", pad_inches = 0.04)
        buffer.seek(0)
        with Image.open(buffer) as rendered:
            rgb = rendered.convert("RGB")

    white = Image.new("RGB", rgb.size, "white")
    bounds = ImageChops.difference(rgb, white).getbbox()
    rgb.crop(bounds).save(fp_out, dpi = (dpi, dpi))
    plt.close(fig)
    print(f"Figure saved to {fp_out}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--dpi", type = int, default = 300,
                        help = "PNG resolution")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read("config.ini")
    args = parse_option(config)
    main(config, args)
