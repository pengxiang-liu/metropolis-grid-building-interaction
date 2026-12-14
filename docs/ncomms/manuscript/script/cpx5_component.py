# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports schematic MUBEX components as transparent PNGs.
Text uses Arial; mathematical expressions use Computer Modern.
Curves, routing probabilities and weights are illustrative examples.
"""

import os
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.transforms import Bbox


COLORS = {
    "ink": "#253443", "muted": "#617180", "edge": "#CAD4DD",
    "blue": "#3976B7", "orange": "#CB8737", "green": "#4B8B72",
    "routing": "#B35A63", "expert": "#177D83", "feature": "#536D82"
}


# ----------------------------------------------------------------------- #
# create a canvas with ten drawing units per millimetre
def create_canvas(width, height):

    fig = plt.figure(figsize = (width / 254, height / 254))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim = (0, width), ylim = (height, 0))
    ax.axis("off")
    return fig, ax


# ----------------------------------------------------------------------- #
# save a transparent image and close its figure
def save_image(fig, fp, dpi, **kwargs):

    fig.savefig(fp, dpi = dpi, transparent = True,
                pad_inches = 0, **kwargs)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# export five black formulas with sequential indices
def export_math(fp_dir, dpi):

    formulas = [
        (r"$\mathbf{p}_u$", 6.3),
        (r"$\mathbf{p}_c$", 6.3),
        (r"$\mathbf{p}_u\otimes\mathbf{p}_c$", 6.2),
        (r"$\alpha_{ek}=g_e\,w_{ek}$", 7.8),
        (r"$\hat{\mathbf{y}}^{(m)}=\sum_e"
         r"\boldsymbol{\alpha}_e^{\mathsf{T}}\mathbf{R}^{(m)}_e$",
         7.7)
    ]
    for index, (formula, size) in enumerate(formulas, 1):
        fig = plt.figure(figsize = (4, 1))
        text = fig.text(0.5, 0.5, formula, fontsize = size,
                        color = "black", ha = "center", va = "center")
        fig.canvas.draw()
        bounds = text.get_window_extent(fig.canvas.get_renderer())
        bounds = Bbox.from_extents(
            bounds.x0 - 1.5, bounds.y0 - 1.5,
            bounds.x1 + 1.5, bounds.y1 + 1.5
        ).transformed(fig.dpi_scale_trans.inverted())
        fp = os.path.join(fp_dir, f"math_{index:02}.png")
        save_image(fig, fp, dpi, bbox_inches = bounds)


# ----------------------------------------------------------------------- #
# create twenty distinct library profiles on one common scale
def create_library_profiles():

    x = np.linspace(0, 1, 240)

    def bell(center, width):
        return np.exp(-((x - center) / width) ** 2)

    def sigmoid(center, width):
        return 1 / (1 + np.exp(-(x - center) / width))

    def plateau(start, stop, width = 0.035):
        return sigmoid(start, width) - sigmoid(stop, width)

    profiles = np.array([
        0.12 + 0.52 * bell(0.27, 0.12) + 0.78 * bell(0.71, 0.14),
        0.12 + 0.70 * plateau(0.22, 0.80, 0.055),
        0.14 + 0.76 * bell(0.23, 0.13),
        0.14 + 0.76 * bell(0.77, 0.13),
        0.10 + 0.76 * sigmoid(0.53, 0.10),
        0.88 - 0.73 * sigmoid(0.44, 0.085),
        0.18 + 0.61 * (2 * x - 1) ** 2,
        0.13 + 0.72 * np.sin(np.pi * x) ** 1.3,
        0.81 - 0.62 * bell(0.33, 0.18),
        0.10 + 0.23 * sigmoid(0.36, 0.09) + 0.57 * bell(0.79, 0.085),
        0.12 + 0.37 * bell(0.17, 0.065) + 0.71 * bell(0.48, 0.085)
        + 0.49 * bell(0.83, 0.075),
        0.47 + 0.15 * np.sin(2 * np.pi * x - 0.6)
        + 0.13 * np.sin(6 * np.pi * x + 0.5),
        0.10 + 0.66 * plateau(0.14, 0.56, 0.025)
        + 0.31 * bell(0.83, 0.075),
        0.12 + 0.78 * np.exp(-4.4 * x) + 0.08 * bell(0.75, 0.13),
        0.12 + 0.76 * np.expm1(3.5 * x) / np.expm1(3.5),
        0.10 + 0.39 * bell(0.30, 0.23) + 0.63 * bell(0.60, 0.16),
        0.13 + 0.76 * bell(0.50, 0.055),
        0.10 + 0.64 * bell(0.14, 0.19) + 0.57 * bell(0.87, 0.20),
        0.10 + 0.34 * plateau(0.09, 0.26, 0.015)
        + 0.65 * plateau(0.40, 0.57, 0.02)
        + 0.46 * plateau(0.73, 0.91, 0.018),
        0.18 + 0.53 * x + 0.105 * np.sin(5 * np.pi * x - 0.3)
    ])
    return x, profiles / profiles.max()


# ----------------------------------------------------------------------- #
# draw a library thumbnail in the original model diagram's style
def draw_library_profile(ax, x, y):

    ax.set(xlim = (0, 140), ylim = (94, 0))
    ax.axis("off")
    ax.add_patch(Rectangle(
        (2, 2), 136, 90, facecolor = "none",
        edgecolor = COLORS["ink"], linewidth = 0.55
    ))
    for start, stop in [((18, 77), (130, 77)), ((18, 77), (18, 12))]:
        ax.add_patch(FancyArrowPatch(
            start, stop, arrowstyle = "-|>", mutation_scale = 5.2,
            color = COLORS["ink"], linewidth = 0.65,
            shrinkA = 0, shrinkB = 0
        ))
    ax.plot(26 + 98 * x, 71 - 51 * y,
            color = COLORS["blue"], linewidth = 1.05)


# ----------------------------------------------------------------------- #
# export twenty individual library curves
def export_library(fp_dir, dpi):

    x, profiles = create_library_profiles()
    for i, y in enumerate(profiles, 1):
        fig, ax = create_canvas(140, 94)
        draw_library_profile(ax, x, y)
        save_image(fig, os.path.join(fp_dir, f"library_{i:02}.png"), dpi)


# ----------------------------------------------------------------------- #
# export the ten normalized expert weights
def export_others(fp_dir, dpi):

    weights = [0.05, 0.07, 0.10, 0.08, 0.22,
               0.13, 0.09, 0.12, 0.08, 0.06]
    fig, ax = create_canvas(148, 48)
    for i, value in enumerate(weights):
        ax.add_patch(Rectangle(
            (9 + i * 12.8, 40 - value * 128), 8.6, value * 128,
            facecolor = COLORS["expert"], edgecolor = "none"
        ))
    save_image(fig, os.path.join(fp_dir, "expert_weights.png"), dpi)


# ----------------------------------------------------------------------- #
# export the use-year outer-product heatmap
def export_routing(fp_dir, dpi):

    use = np.exp(-((np.arange(10) - 4.0) / 2.3) ** 2)
    year = np.exp(-((np.arange(8) - 3.0) / 1.7) ** 2)
    joint = np.outer(use / use.sum(), year / year.sum())
    fig, ax = create_canvas(80, 100)
    for i in range(10):
        for j in range(8):
            color = plt.cm.viridis(0.08 + 0.70 * joint[i, j] / joint.max())
            ax.add_patch(Rectangle(
                (j * 10, i * 10), 8.7, 8.7,
                facecolor = color, edgecolor = "none"
            ))
    save_image(fig, os.path.join(fp_dir, "heatmap.png"), dpi)


# ----------------------------------------------------------------------- #
# export the three final operating-mode load curves on a common scale
def export_outputs(fp_dir, dpi):

    x = np.linspace(0, 1, 140)
    y = (0.13 + 0.36 * np.exp(-((x - 0.30) / 0.13) ** 2)
         + 0.63 * np.exp(-((x - 0.67) / 0.16) ** 2))
    modes = [
        ("excessive", "orange", 1.20),
        ("typical", "blue", 1.00),
        ("efficient", "green", 0.74)
    ]
    for mode, color, scale in modes:
        fig, ax = create_canvas(257.62, 51.62)
        ax.plot([3.81, 253.81], [47.81, 47.81],
                color = COLORS["edge"], linewidth = 0.45)
        ax.plot([3.81, 3.81], [3.81, 47.81],
                color = COLORS["edge"], linewidth = 0.45)
        ax.plot(8.81 + 239 * x, 45.81 - y * scale * 43,
                color = COLORS[color], linewidth = 1.1)
        save_image(fig, os.path.join(fp_dir, f"load_{mode}.png"), dpi)


# ----------------------------------------------------------------------- #
# create the five component folders relative to the manuscript directory
def export_components(args):

    fp_man = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fp_dir = os.path.join(fp_man, "figure", "cpx5_mubex")
    exporters = {
        "math": export_math, "library": export_library,
        "others": export_others, "routing": export_routing,
        "outputs": export_outputs
    }
    style = {"font.family": "Arial", "mathtext.fontset": "cm"}
    with plt.rc_context(style):
        for folder, exporter in exporters.items():
            fp_out = os.path.join(fp_dir, folder)
            os.makedirs(fp_out, exist_ok = True)
            exporter(fp_out, args.dpi)
    print(f"Components saved to {fp_dir}")


# ----------------------------------------------------------------------- #
# parse the export resolution
def parse_option():

    parser = argparse.ArgumentParser(description = "MUBEX components")
    parser.add_argument("--dpi", type = int, default = 1200,
                        help = "PNG resolution")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    args = parse_option()
    export_components(args)
