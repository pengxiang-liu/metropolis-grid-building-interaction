# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot baseline electricity supply shares across annual scenarios."""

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
    "wind": "#45B9DE", "solar": "#F2B632",
}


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
                          "optimize_generation.xlsx")
    fp_cpx = os.path.join(fp_dir, "figure", "cpx4_interaction")
    fp_dmp = os.path.join(fp_cpx, "generation")
    fp_out = os.path.join(fp_dmp, "generation.png")
    os.makedirs(fp_dmp, exist_ok = True)

    # load the city summaries
    cities = pd.read_csv(fp_cit)["city_ascii"]
    sheets = pd.read_excel(fp_tab, sheet_name = None)

    # create the paired rings for each city
    fig = plt.figure(figsize = (17.15, 3.04))
    grid = fig.add_gridspec(
        2, 6, left = 0.002, right = 0.998, bottom = 0.09, top = 0.998,
        hspace = 0.04, wspace = 0.29
    )
    visible = set()
    for i, city in enumerate(cities):
        panel = grid[i // 6, i % 6]
        bounds = panel.get_position(fig)
        title = f"c{i + 1}   {city.replace('_', ' ')}"
        fig.text(bounds.x0, bounds.y1, title, va = "top",
                 fontsize = 14, fontweight = "bold")
        pair = panel.subgridspec(
            2, 2, height_ratios = [0.18, 1], wspace = 0, hspace = 0
        )
        for j, scale in enumerate((1, 5)):
            ax = fig.add_subplot(pair[1, j])
            totals = summarize_generation(sheets.get(city), city, scale)
            plot_ring(ax, totals, scale)
            visible.update(totals.index)

    # add the shared legend and save
    handles = []
    for fuel, color in SOURCE_COLORS.items():
        if fuel in visible:
            label = "Grid imports" if fuel == "grid" else fuel.capitalize()
            handles.append(Patch(facecolor = color, label = label))
    if handles:
        fig.legend(handles = handles, loc = "lower center",
                   ncol = len(handles), frameon = False,
                   borderaxespad = 0, borderpad = 0)
    save_panel(fig, fp_out, dpi)


# ----------------------------------------------------------------------- #
# pool energy by source across complete baseline scenarios
def summarize_generation(df, city, scale):

    fuels = list(SOURCE_COLORS)
    data = pd.DataFrame(columns = fuels, dtype = float)
    if df is not None:
        baseline = df["opr_bench"] == "baseline"
        cases = df.loc[baseline & (df["vre_scale"] == scale)]
        if cases["scenario"].duplicated().any():
            raise ValueError(f"Duplicate baseline scenario: {city}, "
                             f"scale {scale}")
        data = cases.loc[:, fuels]
        data = data.loc[np.isfinite(data).all(axis = 1)]
    if len(data) != 16:
        print(f"{city}, baseline penetration {scale / 5:g}: "
              f"{len(data)}/16 complete scenarios")

    totals = data.sum()
    if (totals < 0).any():
        raise ValueError(f"Negative generation: {city}, scale {scale}")
    return totals[totals > 0]


# ----------------------------------------------------------------------- #
# draw one energy mix and label its renewable penetration
def plot_ring(ax, totals, scale):

    label = f"{scale / 5:.0%}"
    ax.set_aspect("equal", anchor = "N")
    ax.axis("off")
    if totals.empty:
        ax.text(0.5, 0.5, f"{label} pen.\nNo data",
                transform = ax.transAxes, ha = "center", va = "center",
                fontweight = "bold", color = "#52606B")
        return

    colors = [SOURCE_COLORS[fuel] for fuel in totals.index]
    wedge = dict(width = 0.49, edgecolor = "white", linewidth = 0.5)
    ax.pie(totals, colors = colors, startangle = 90, counterclock = False,
           radius = 1.17, wedgeprops = wedge)
    ax.annotate(label, (0, 0), xytext = (0, 5),
                textcoords = "offset points", ha = "center", va = "center",
                fontweight = "bold")
    ax.annotate("pen.", (0, 0), xytext = (0, -6),
                textcoords = "offset points", ha = "center", va = "center",
                fontsize = 9.5)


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
