# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot mean renewable shares and paired changes for the studied cities."""

import os
import configparser
import argparse
from io import BytesIO

import matplotlib
import pandas as pd
from PIL import Image, ImageChops

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


STYLE = {
    "font.family": "Arial", "font.size": 10.5, "axes.labelsize": 12,
    "axes.linewidth": 0.7, "legend.fontsize": 12,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
}

CURVE_STYLES = {
    "baseline": dict(color = "#21668C", linestyle = "-", marker = ".",
                     markersize = 5, markeredgewidth = 1, linewidth = 1.4),
    "flexible": dict(color = "#B95216", linestyle = "--", marker = "s",
                     markersize = 3, markeredgewidth = 0, linewidth = 1.4),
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
                          "optimize_penetration.xlsx")
    fp_cpx = os.path.join(fp_dir, "figure", "cpx4_interaction")
    fp_dmp = os.path.join(fp_cpx, "penetration")
    fp_out = os.path.join(fp_dmp, "penetration.png")
    os.makedirs(fp_dmp, exist_ok = True)

    # load the city summaries
    cities = pd.read_csv(fp_cit)["city_ascii"]
    sheets = pd.read_excel(fp_tab, sheet_name = None)

    # create the city panels
    scales = range(1, 6)
    fig = plt.figure(figsize = (9, 13.2))
    heading_height = 0.019
    grid = fig.add_gridspec(
        4, 3, left = 0.0765, right = 0.997, bottom = 0.061,
        top = 1 - heading_height, wspace = 0.38, hspace = 0.33
    )
    change_handles = []
    for i, city in enumerate(cities):
        sub = grid[i // 3, i % 3].subgridspec(
            2, 1, height_ratios = [3, 1], hspace = 0.15
        )
        ax = fig.add_subplot(sub[0])
        bx = fig.add_subplot(sub[1], sharex = ax)
        bounds = ax.get_position()
        left = bounds.x0 - 0.46 / fig.get_figwidth()
        top = bounds.y1 + heading_height
        title = dict(va = "top", fontsize = 14, fontweight = "bold")
        fig.text(left, top, f"a{i + 1}", **title)
        fig.text(left + 0.43 / fig.get_figwidth(), top,
                 city.replace("_", " "), **title)

        if city in sheets:
            curves, change_stats = summarize_city(sheets[city], scales)
            if curves.notna().any().any():
                plot_shares(ax, curves)
                handles = plot_changes(bx, change_stats, scales)
                fig.align_ylabels([ax, bx])
                if handles:
                    change_handles = handles
                continue
        ax.axis("off")
        bx.axis("off")

    # add the shared legend and save
    handles = []
    for mode, style in CURVE_STYLES.items():
        label = f"{mode.capitalize()} ({mode[0].upper()})"
        handles.append(Line2D([], [], label = label, **style))
    handles.extend(change_handles)
    fig.legend(
        handles = handles, loc = "lower center", ncol = len(handles),
        frameon = False, bbox_to_anchor = (0.5, 0),
        borderaxespad = 0, borderpad = 0
    )
    save_panel(fig, fp_out, dpi)


# ----------------------------------------------------------------------- #
# summarize renewable shares and paired percentage-point changes
def summarize_city(df, scales):

    shares = df.set_index("vre_scale")
    shares = shares.reindex(columns = list(CURVE_STYLES)) * 100
    paired = shares.dropna()
    # Prefer means from the same scenarios for both curves.
    means = paired.groupby(level = "vre_scale").mean()
    fallback = shares.groupby(level = "vre_scale").mean()
    curves = means.combine_first(fallback).reindex(scales)
    changes = paired["flexible"] - paired["baseline"]
    changes = changes.loc[changes.index.isin(scales)]
    groups = changes.groupby(level = "vre_scale")
    change_stats = pd.DataFrame({"mean": groups.mean(),
                                 "sd": groups.std(ddof = 0)})
    return curves, change_stats


# ----------------------------------------------------------------------- #
# plot annual renewable shares
def plot_shares(ax, curves):

    for mode, offset in zip(CURVE_STYLES, [(4, -7), (-4, 7)]):
        ax.plot(curves.index, curves[mode], **CURVE_STYLES[mode])
        for x, y in curves[mode].dropna().items():
            ax.annotate(
                f"{y:.1f}", (x, y), xytext = offset,
                textcoords = "offset points", ha = "center",
                va = "top" if offset[1] < 0 else "bottom",
                fontsize = 9.5, color = "black"
            )
    ax.set_ylabel("Renewable\nshare (%)")
    ax.margins(y = 0.18)
    ax.tick_params(axis = "x", labelbottom = False, length = 0)
    style_axis(ax, 4)


# ----------------------------------------------------------------------- #
# plot the mean change and one population standard deviation
def plot_changes(ax, change_stats, scales):

    center = change_stats["mean"]
    sd = change_stats["sd"]
    handles = []
    if not change_stats.empty:
        bars = ax.bar(center.index, center, width = 0.62, bottom = 0,
                      facecolor = "#DFAC89", edgecolor = "#965E40",
                      linewidth = 0.85, label = "Mean gain (F − B)",
                      zorder = 3)
        interval = ax.errorbar(
            center.index, center, yerr = sd, fmt = "none",
            ecolor = "#314752", elinewidth = 0.8, capsize = 2.2,
            capthick = 0.8, label = "Standard deviation", zorder = 4
        )
        handles = [bars, interval]

    ax.set(xlabel = "Nominal penetration (%)", ylabel = "Gain\n(pp)",
           xlim = (0.2, scales[-1] + 0.8), xticks = scales,
           xticklabels = [f"{scale * 20:g}" for scale in scales])
    ax.axhline(0, color = "#617180", linewidth = 0.6)
    ax.margins(y = 0.15)
    if (center - sd).ge(0).all():
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax if ymax > 0 else 1)
    style_axis(ax, 3)
    return handles


# ----------------------------------------------------------------------- #
# format the shared city axes
def style_axis(ax, bins):

    ax.yaxis.set_major_locator(MaxNLocator(nbins = bins))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis = "y", color = "#DFE3E8", linewidth = 0.5)
    ax.set_axisbelow(True)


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
