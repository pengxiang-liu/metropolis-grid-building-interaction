# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot the impact of building attributes on load flexibility by city."""

import os
import configparser
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from tqdm import tqdm
from matplotlib.collections import PatchCollection
from PIL import Image
from cpx2_impact_weather import (
    LABEL_SIZE, MATH_FONT, TICK_SIZE, TITLE_SIZE, TOTAL_HEIGHT,
    figure_canvas, output_dirs, parse_option, save_tile_grid
)


REGIONS = {
    "New_York": "North America", "London": "Western Europe",
    "Beijing": "China", "Tokyo": "Japan",
    "Singapore": "Singapore", "Melbourne": "Australia"
}
TILE = (1240, 1180)
EUI_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "relative_eui", [
        "#19786f", "#81bcb2", "#f4e7be", "#e7a45f", "#b65020"
    ]
)
EUI_NORM = mpl.colors.Normalize(0, 1)


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    fp_misc = config.get("path", "misc")
    fp_std = os.path.join(fp_misc, "standardization")
    fp_cit = os.path.join(fp_misc, "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_xls = os.path.join(fp_tab, "evaluate_attribute.xlsx")
    singles, panels = output_dirs(config, args, "impact_attribute")

    df_cit = pd.read_csv(fp_cit)
    with pd.ExcelFile(fp_xls) as workbook:
        for city in tqdm(df_cit["city_ascii"]):
            process_city(city, singles, workbook, fp_std)

    paths = [singles / f"{city}.png" for city in REGIONS]
    save_panel(paths, panels / "impact_attribute.png")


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
# normalize EUI colors within each building use
def relative_eui(eui):

    colors = []
    # taper the color bias from one part per million (oldest) to zero
    age_weight = np.linspace(1.0, 0.0, eui.shape[1])
    for row in eui.to_numpy(dtype = float):
        bias = max(np.max(np.abs(row)), 1.0) * 1e-6 * age_weight
        values = row + bias
        low, high = np.min(values), np.max(values)
        if high == low:
            colors.append(np.zeros_like(values))
        else:
            colors.append((values - low) / (high - low))
    return np.array(colors)


# ----------------------------------------------------------------------- #
# load the attribute tables and plot one city
def process_city(city, fp_dmp, workbook, fp_std):

    years, uses = load_attribute_labels(fp_std, city)
    df = workbook.parse(city).set_index(["filename", "index"])
    eui = df.loc["energy_use_intensity"].loc[list(uses), list(years)]
    flex = df.loc["energy_use_flexibility"].loc[list(uses), list(years)]
    flex = flex.to_numpy()

    fig = figure_canvas(*TILE)
    ax = fig.add_axes([0.045, 0.048, 0.64, 0.842])
    title = REGIONS.get(city, city.replace("_", " "))
    if city in REGIONS:
        index = list(REGIONS).index(city) + 1
        title = f"a{index}) {title}"
    fig.text(0.50, 0.985, title, ha = "center", va = "top",
             fontsize = TITLE_SIZE, weight = "bold")

    plot_heatmap(ax, flex, relative_eui(eui), list(years.values()),
                 list(uses.values()))
    plot_summary(ax, flex)
    fig.savefig(os.path.join(fp_dmp, f"{city}.png"))
    plt.close(fig)


# ----------------------------------------------------------------------- #
# plot each building category's EUI as color and flexibility as size
def plot_heatmap(ax, flex, colors, years, uses):

    radii = flex / np.max(flex) * 0.35 + 0.05
    circles = [plt.Circle((col, row), radius = radius)
               for (row, col), radius in np.ndenumerate(radii)]
    ax.add_collection(PatchCollection(
        circles, array = colors.ravel(), cmap = EUI_CMAP, norm = EUI_NORM
    ))

    # center ticks on the circles and grid lines between cells
    ax.set_xticks(np.arange(len(years)), years)
    ax.set_yticks(np.arange(len(uses)), uses)
    ax.set_xticks(np.arange(len(years) + 1) - 0.5, minor = True)
    ax.set_yticks(np.arange(len(uses) + 1) - 0.5, minor = True)
    ax.grid(which = "minor", color = "0.85", linewidth = 0.6)
    ax.tick_params(which = "major", labelsize = TICK_SIZE, length = 2, pad = 2)
    ax.tick_params(which = "minor", bottom = False, left = False)
    ax.set_xlim(-0.5, len(years) - 0.5)
    ax.set_ylim(len(uses) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_title("EUI (color) and NLF (size)", fontsize = LABEL_SIZE)


# ----------------------------------------------------------------------- #
# align mean flexibility and its standard deviation with the heatmap rows
def plot_summary(ax, flex):

    mean = np.mean(flex, axis = 1)
    std = np.std(flex, axis = 1)
    summary = ax.inset_axes([1.07, 0, 0.38, 1], sharey = ax)
    summary.errorbar(mean, np.arange(len(mean)), xerr = std, fmt = "o",
                     color = "0.25", markersize = 4, elinewidth = 1,
                     capsize = 2)
    for i, value in enumerate(mean):
        summary.annotate(f"{value:.1%}", (value, i), xytext = (0, 4),
                         textcoords = "offset points", ha = "center",
                         va = "bottom", fontsize = TICK_SIZE)
    summary.set_title(r"NLF (mean $\pm$ SD)", fontsize = LABEL_SIZE,
                      math_fontfamily = MATH_FONT)
    summary.tick_params(labelsize = TICK_SIZE, length = 2, pad = 2)
    summary.yaxis.set_visible(False)
    summary.spines[["top", "left", "right"]].set_visible(False)
    summary.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins = 3))
    summary.xaxis.set_major_formatter(lambda x, pos: f"{x * 100:g}%")
    summary.margins(x = 0.12)
    summary.set_axisbelow(True)
    summary.grid(axis = "x", color = "0.9", linewidth = 0.6)


# ----------------------------------------------------------------------- #
# assemble the city heatmaps with their shared EUI colorbar
def save_panel(paths, fp_out):

    footer = figure_canvas(2 * TILE[0], TOTAL_HEIGHT - 3 * TILE[1])
    cax = footer.add_axes([0.22, 0.62, 0.56, 0.19])
    scale = mpl.cm.ScalarMappable(norm = EUI_NORM, cmap = EUI_CMAP)
    footer.colorbar(scale, cax = cax, orientation = "horizontal",
                    ticks = [])
    cax.invert_xaxis()

    labels = [(0.20, "High EUI", "right"), (0.80, "Low EUI", "left")]
    for x, label, align in labels:
        footer.text(x, 0.715, label, ha = align, va = "center",
                    fontsize = LABEL_SIZE)
    caption = "Relative EUI within each city and building use"
    footer.text(0.5, 0.25, caption, ha = "center", va = "center",
                fontsize = LABEL_SIZE)
    footer.canvas.draw()
    rgba = np.asarray(footer.canvas.buffer_rgba())
    with Image.fromarray(rgba) as legend:
        save_tile_grid(paths, 2, TILE, fp_out, footer = legend)
    plt.close(footer)


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read("config.ini")
    plt.switch_backend("Agg")
    plt.rc("font", family = "Arial", size = 9.5)
    main(config, parse_option(config))
