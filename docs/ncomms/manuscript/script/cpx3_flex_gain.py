# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot building flexibility gains and distributions after electrification."""

import os
import configparser
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter
from PIL import Image, ImageChops
from tempfile import NamedTemporaryFile


BEFORE, AFTER = "#64439F", "#B95216"
SCENARIOS = ("Before electrification", "After electrification")
SUMMARY_COLUMNS = ["mean_before", "mean_after", "gain_share"]
GRID_COLOR = "#DFE3E8"


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular", "estimate_flex_gain.xlsx")
    fp_dmp = os.path.join(fp_dir, "figure", "cpx3_renovation", "flex_gain")
    os.makedirs(fp_dmp, exist_ok = True)

    cities = pd.read_csv(fp_cit).sort_values("index").set_index("city_ascii")
    titles = cities["city"].to_dict()
    sheets = pd.read_excel(fp_tab, sheet_name = cities.index.tolist(),
                           index_col = 0)
    summary = pd.DataFrame([df.iloc[0][SUMMARY_COLUMNS] for df in sheets.values()],
                           index = [titles[city] for city in sheets])

    save_figure(plot_dumbbell(summary), os.path.join(fp_dmp, "dumbbell.png"))
    save_figure(plot_ecdf(sheets, titles), os.path.join(fp_dmp, "ecdf.png"))


# ----------------------------------------------------------------------- #
# compare city means in the manuscript's city order
def plot_dumbbell(df):

    df = df.assign(gain_pp = (df["mean_after"] - df["mean_before"]) * 100)
    rows = np.arange(len(df))
    fig = plt.figure(figsize = (2.8, 2.75))
    ax = fig.add_axes([0.24, 0.12, 0.42, 0.69])
    ax.set_axisbelow(True)
    ax.grid(axis = "x", color = GRID_COLOR, linewidth = 0.55)
    ax.hlines(rows, df["mean_before"], df["mean_after"], color = "#A6AFBC",
              linewidth = 1.2)

    # The smaller filled dot sits inside the ring when the means coincide.
    before, = ax.plot(df["mean_before"], rows, "o", color = BEFORE,
                      markerfacecolor = "white", markeredgewidth = 1.0,
                      markersize = 5.2, zorder = 3)
    after, = ax.plot(df["mean_after"], rows, "o", color = AFTER,
                     markeredgewidth = 0, markersize = 3.3, zorder = 4)

    right = max(0.2, np.ceil(df["mean_after"].max() * 25) / 25)
    ax.set_xlim(-0.045 * right, 1.035 * right)
    ax.set_xticks(np.linspace(0, right, 3))
    ax.set_yticks([])
    ax.set_ylim(len(df) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals = 0))
    ax.tick_params(axis = "x", length = 2, width = 0.55, pad = 2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#A6AFBC")
    ax.spines["bottom"].set_linewidth(0.55)

    bounds = ax.get_position()
    label_x = 0.02
    for row, item in enumerate(df.itertuples()):
        y = 1 - (row + 0.5) / len(df)
        y = bounds.y0 + y * bounds.height
        fig.text(label_x, y, item.Index, va = "center")
        fig.text(0.755, y, format_gain(item.gain_pp), ha = "center",
                 va = "center")
        fig.text(0.916, y, f"{item.gain_share:.1%}", ha = "center",
                 va = "center")

    for x, label in [((bounds.x0 + bounds.x1) / 2, "Mean shiftable\nload ratio"),
                     (0.755, "Gain\n(pp)"), (0.916, "Buildings\nwith gain")]:
        fig.text(x, 0.83, label, ha = "center", va = "bottom",
                 fontweight = "bold")
    fig.text(label_x, 0.997, "b", va = "top", fontsize = 8, fontweight = "bold")
    fig.legend((before, after), SCENARIOS, loc = "upper center",
               bbox_to_anchor = (0.54, 0.997), borderaxespad = 0,
               ncols = 2, frameon = False, handlelength = 1.15,
               handletextpad = 0.35, columnspacing = 1.05)
    fig.text(0.5, 0.002, "Ratios use equivalent annual electricity demand.",
             ha = "center", va = "bottom", fontsize = 6.4)
    return fig


# ----------------------------------------------------------------------- #
# retain significant digits for gains below one hundredth of a point
def format_gain(value):

    if value == 0:
        return "0"
    return f"{value:+.2g}" if abs(value) < 0.01 else f"{value:+.2f}"


# ----------------------------------------------------------------------- #
# compare empirical distributions on the same scales
def plot_ecdf(sheets, titles):

    fig, axes = plt.subplots(6, 2, figsize = (2.8, 5.3), sharex = True,
                             sharey = True)
    fig.subplots_adjust(left = 0.136, right = 0.965, top = 0.974,
                        bottom = 0.091, wspace = 0.33, hspace = 0.38)
    heading_left, heading_width = 0.047, 0.475

    xmin = -0.008
    for i, (city, df) in enumerate(sheets.items()):
        ax = axes.flat[i]
        x = np.r_[xmin, df.index.to_numpy(dtype = float)]
        ax.step(x, np.r_[0, df["cdf_before"]], where = "post", color = BEFORE,
                linewidth = 1.1, label = SCENARIOS[0])
        ax.step(x, np.r_[0, df["cdf_after"]], where = "post", color = AFTER,
                linewidth = 1.1, linestyle = (0, (3, 2)), label = SCENARIOS[1])

        # Place the number at the cell's left edge on the city title line.
        left = heading_left + (i % 2) * heading_width
        top = ax.get_position().y1 + 0.023
        fig.text(left + 0.013 * heading_width, top, f"c{i + 1}", va = "top",
                 fontsize = 6.2, fontweight = "bold")
        fig.text(left + 0.53 * heading_width, top, titles[city], ha = "center",
                 va = "top", fontsize = 6.8, fontweight = "bold")
        ax.set_axisbelow(True)
        ax.grid(color = GRID_COLOR, linewidth = 0.45)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#A6AFBC")
            ax.spines[side].set_linewidth(0.55)
        ax.tick_params(length = 2, width = 0.55, pad = 2, labelsize = 6)

    ax = axes[0, 0]
    ax.set(xlim = (xmin, 0.30), ylim = (-0.025, 1.025),
           xticks = [0, 0.1, 0.2, 0.3], yticks = [0, 0.5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals = 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals = 0))

    fig.supxlabel("Shiftable load ratio", x = 0.55, y = 0.042, fontsize = 6.5)
    fig.supylabel("Cumulative share of sampled buildings", x = 0.001,
                  y = 0.55, fontsize = 6.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc = "lower center", bbox_to_anchor = (0.5, 0.017),
               borderaxespad = 0, borderpad = 0,
               ncols = 2, frameon = False, fontsize = 6.5, handlelength = 1.4,
               handletextpad = 0.35, columnspacing = 1.05)
    return fig


# ----------------------------------------------------------------------- #
# trim the outside white pixels and preserve the canvas size for assembly
def save_figure(fig, fp_out):

    try:
        with NamedTemporaryFile(dir = os.path.dirname(fp_out) or os.curdir,
                                suffix = os.path.splitext(fp_out)[1],
                                delete_on_close = False) as temp:
            staged = temp.name
            temp.close()
            fig.savefig(staged, dpi = 600, facecolor = "white")
            with Image.open(staged) as source:
                img = source.convert("RGB")
            background = Image.new("RGB", img.size, "white")
            bounds = ImageChops.difference(img, background).getbbox()
            img = img.crop(bounds).resize(img.size, Image.Resampling.LANCZOS)
            img.save(staged, dpi = (600, 600))
            os.replace(staged, fp_out)
    finally:
        plt.close(fig)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option():

    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "manuscript",
                        help = "document type")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read("config.ini")

    plt.switch_backend("Agg")
    plt.rc("font", family = "Arial", size = 7)
    main(config, parse_option())
