# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots existing geometry clusters for twelve cities.
"""

import os
import configparser
import argparse
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_xls = os.path.join(fp_dir, "data", "tabular", "annotate_clustering.xlsx")
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_out = os.path.join(fp_dmp, "clustering.png")

    cities = pd.read_csv(fp_cit)
    sheets = pd.read_excel(fp_xls, sheet_name = None, index_col = 0)
    os.makedirs(fp_dmp, exist_ok = True)

    # create the panels and reserve a separate row for the legend
    plt.rc("font", family = "Arial", size = 8)
    fig = plt.figure(figsize = (8.5, 9.6), facecolor = "white",
                     constrained_layout = True)
    fig.get_layout_engine().set(w_pad = 0.01, h_pad = 0.01,
                                wspace = 0.03, hspace = 0.015)
    plots, legend = fig.subfigures(2, 1, height_ratios = [1, 0.025])
    axs = plots.subplots(4, 3)
    panels = []
    for i, row in enumerate(cities.itertuples(index = False)):
        ax = axs.flat[i]
        title = f"({chr(97 + i)}) {row.city}"
        panels.append((ax, plot_city(ax, sheets.get(row.city_ascii), title)))

    # explain the shared symbols without implying common cluster meanings
    handles = [
        Line2D([], [], marker = "o", linestyle = "none", color = "0.8",
               markersize = 3, label = "Other attribute groups"),
        Line2D([], [], marker = "*", linestyle = "none", color = "0.2",
               markersize = 8, label = "Existing medoid")
    ]
    legend.legend(handles = handles, loc = "upper center", ncol = 2,
                  frameon = False, fontsize = 7.5, borderaxespad = 0)
    # save the figure
    place_labels(fig, panels)
    fig.savefig(fp_out, dpi = args.dpi, bbox_inches = "tight",
                pad_inches = 0.02)
    plt.close(fig)
    print(f"Figure exported to {fp_out}")


# ----------------------------------------------------------------------- #
# show the prepared clusters on the full city embedding
def plot_city(ax, data, title):

    ax.set_title(title, loc = "left", fontsize = 10,
                 fontweight = "bold", pad = 18)
    ax.set_xlabel("t-SNE 1", labelpad = 2)
    ax.set_ylabel("t-SNE 2", labelpad = 2)
    ax.set_box_aspect(0.85)
    ax.set_aspect("equal", adjustable = "datalim")
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("0.7")
    ax.tick_params(labelsize = 6.5, length = 2, pad = 2)
    ax.locator_params(nbins = 4)
    if data is None or data.empty:
        ax.text(0.5, 0.5, "Data unavailable", ha = "center",
                va = "center", color = "0.6", transform = ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        return []

    background = data[data.cluster.isna()]
    medoids = data.dropna(subset = ["medoid"]).sort_values(
        "medoid", key = lambda labels: labels.str[1:].astype(int)
    )
    group = medoids.iloc[0]
    subtitle = (f"{group.use_type.title()} | {group.period}"
                f" | n = {data.cluster.count():,} | k = {len(medoids)}")
    ax.text(0, 1.035, subtitle, transform = ax.transAxes, fontsize = 7,
            color = "0.4")
    ax.scatter(background.tsne_1, background.tsne_2, s = 2, color = "0.8",
               alpha = 0.25, linewidths = 0)
    palette = plt.get_cmap("tab10" if len(medoids) <= 10 else "tab20")
    annotations = []
    for i, center in enumerate(medoids.itertuples()):
        colour = palette(i % palette.N)
        members = data[data.cluster == center.medoid]
        ax.scatter(members.tsne_1, members.tsne_2, s = 3, color = colour,
                   alpha = 0.72, linewidths = 0)
        ax.scatter(center.tsne_1, center.tsne_2, marker = "*", s = 55,
                   facecolor = colour, edgecolor = "0.15",
                   linewidth = 0.6, zorder = 3)
        label = ax.annotate(
            center.medoid, (center.tsne_1, center.tsne_2), xytext = (3, 4),
            textcoords = "offset points", fontsize = 6.5, zorder = 4
        )
        label.set_path_effects([
            patheffects.withStroke(linewidth = 1.5, foreground = "white")
        ])
        label.set_in_layout(False)
        annotations.append(label)
    ax.margins(0.12)
    return annotations


# ----------------------------------------------------------------------- #
# place cluster labels around nearby medoids without overlapping
def place_labels(fig, panels):

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = renderer.points_to_pixels(1)
    offsets = [(dx * d, dy * d) for d in range(4, 49, 4)
               for dx, dy in [(1, 1), (-1, 1), (1, -1), (-1, -1),
                              (0, 1), (0, -1), (1, 0), (-1, 0)]]
    for ax, labels in panels:
        if not labels:
            continue
        bounds = ax.get_window_extent(renderer).padded(-pad)
        points = ax.transData.transform([label.xy for label in labels])
        boxes = [Bbox.from_bounds(x - 4 * pad, y - 4 * pad,
                                  8 * pad, 8 * pad)
                 for x, y in points]
        for label in labels:
            for dx, dy in offsets:
                label.set_position((dx, dy))
                label.set_ha("left" if dx > 0 else "right" if dx < 0
                             else "center")
                label.set_va("bottom" if dy > 0 else "top" if dy < 0
                             else "center")
                box = label.get_window_extent(renderer).padded(pad)
                if (bounds.contains(*box.p0) and bounds.contains(*box.p1)
                        and not any(box.overlaps(b) for b in boxes)):
                    break
            else:
                raise ValueError(f"Cannot place label: {label.get_text()}")
            boxes.append(box)
            if max(abs(dx), abs(dy)) > 8:
                ax.annotate("", label.xy, xytext = (dx, dy),
                            textcoords = "offset points",
                            arrowprops = dict(arrowstyle = "-",
                                              color = "0.5",
                                              lw = 0.4, shrinkB = 4))


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    parser = argparse.ArgumentParser(description = "Plot city clusters")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    parser.add_argument("--dpi", type = int, default = 300,
                        help = "PNG resolution")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    fp_cfg = Path(__file__).resolve().parents[4] / "config.ini"

    # read the configuration relative to this repository
    config = configparser.ConfigParser()
    config.read(fp_cfg, encoding = "utf-8")
    args = parse_option(config)
    main(config, args)
