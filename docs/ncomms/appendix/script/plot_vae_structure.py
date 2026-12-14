# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script plots the ResNet-VAE structure with a clustering branch.

The feature maps use vector gradients and shallow 2.5D faces. The input
and reconstruction remain flat images. The reconstruction repeats the
input as a schematic placeholder. Only a PNG figure is exported.
"""

import os
import configparser
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from matplotlib import colors
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path as DrawingPath
from matplotlib.transforms import Bbox


# ----------------------------------------------------------------------- #
# global settings
FP_ROOT = Path(__file__).resolve().parents[4]
CANVAS_WIDTH, CANVAS_HEIGHT = 1920, 665
FIGURE_WIDTH = 12
STYLE = {"font.family": "Arial", "mathtext.fontset": "cm"}
LINEWIDTHS = {"connection": 1.25, "outline": 1.05, "division": 0.8}
GRADIENT_STEPS = 48
PALETTE = {
    "ink": "#263440", "line": "#63717B", "muted": "#68747D",
    "encoder_edge": "#587D9D", "decoder_edge": "#9B738D",
    "mean": "#F3CD8A", "mean_edge": "#C98B28",
    "variance": "#BED4EF", "variance_edge": "#6791C1",
    "latent": "#C9DFB6", "latent_edge": "#789B5E"
}
# stage settings: x, front-face height, front-face width, depth
ENCODER_STAGES = [
    (365, 108, 14, 34), (505, 85, 15, 30),
    (645, 65, 17, 26), (785, 48, 18, 24)
]
DECODER_STAGES = [
    (1238, 64, 14, 24), (1338, 100, 15, 32),
    (1440, 148, 16, 36), (1550, 188, 17, 46)
]
ENCODER_COLORS = ["#ACC6DF", "#8FACD6", "#779CC6", "#5B83AC"]
DECODER_COLORS = ["#EBAAA4", "#DBAAA9", "#D0A8C2", "#BC94B0"]
DECODER_EDGES = ["#B96561", "#AB6D70", "#986B8A", "#8A617F"]


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # set the input and output paths
    fp_src = os.path.join(
        config.get("path", "data"), "Hong_Kong", "preparation",
        "imagery", "footprint", "building", f"{args.uid}.png"
    )
    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_dmp = os.path.join(fp_dir, "figure")
    os.makedirs(fp_dmp, exist_ok = True)

    # load the flat footprint images
    if not os.path.isfile(fp_src):
        raise FileNotFoundError(f"Image does not exist: {fp_src}")
    image = mpimg.imread(fp_src)

    # draw and export the structure
    fig = create_figure(image, image, FIGURE_WIDTH)
    try:
        check_labels(fig)
        export_figure(fig, fp_dmp, args.dpi)
    finally:
        plt.close(fig)
    print(f"Figure exported to {os.path.abspath(fp_dmp)}")


# ----------------------------------------------------------------------- #
# create the figure and assemble the network modules
def create_figure(image, reconstruction, width):

    # set the fonts and canvas
    plt.rcParams.update(STYLE)
    height = width * CANVAS_HEIGHT / CANVAS_WIDTH
    fig = plt.figure(figsize = (width, height), facecolor = "white")
    ax = fig.add_axes(
        [0, 0, 1, 1], xlim = (0, CANVAS_WIDTH),
        ylim = (CANVAS_HEIGHT, 0)
    )
    ax.set_aspect("equal")
    ax.axis("off")

    # connect the encoder, posterior, latent vector, and decoder
    cy = 350
    plot_endpoints(ax, image, reconstruction)
    encoder_end = plot_encoder(ax, cy)
    plot_posterior(ax, encoder_end, cy)
    latent_end = plot_latent(ax, cy)
    plot_decoder(ax, latent_end, cy)
    plot_clustering(ax)
    return fig


# ----------------------------------------------------------------------- #
# plot the input and reconstruction
def plot_endpoints(ax, image, reconstruction):

    draw_footprint(ax, image, 30, 260, 180)
    draw_footprint(ax, reconstruction, 1710, 260, 180)
    draw_text(ax, 120, 219, "Input", 13, weight = "bold")
    draw_text(ax, 1800, 219, "Reconstruction", 12.5, weight = "bold")
    for x in [120, 1800]:
        draw_text(ax, x, 477, r"$1\times64\times64$", 10.5,
                  PALETTE["muted"])


# ----------------------------------------------------------------------- #
# plot the ResNet-18 encoder
def plot_encoder(ax, cy):

    edge = PALETTE["encoder_edge"]
    draw_arrow(ax, (210, cy), (287, cy))
    previous_end = draw_block(
        ax, 287, cy + 14, 14, 132, "#C4D6E6", edge, depth = 28
    )
    draw_text(ax, 308, 479, "Stem", 10.5)
    for i, (x, height, width, depth) in enumerate(ENCODER_STAGES, 1):
        draw_arrow(ax, (previous_end, cy), (x, cy))
        previous_end = draw_residual_stage(
            ax, x, cy, height, width, depth, i
        )
    label = "Residual blocks (\u00d72 per stage)"
    draw_text(ax, 603, 219, label, 11, edge)
    draw_group_label(ax, 274, 906, 526, "ResNet-18 encoder", edge)
    return previous_end


# ----------------------------------------------------------------------- #
# plot the mean and log-variance heads
def plot_posterior(ax, encoder_end, cy):

    fork_x, vector_x, join_x = 913, 963, 1060
    mean_y, variance_y = 304, 447
    draw_line(ax, [(encoder_end, cy), (fork_x, cy)])
    for y in [mean_y, variance_y]:
        points = [(fork_x, cy), (fork_x, y), (vector_x, y)]
        draw_polyline_arrow(ax, points)

    # retain the model's log-variance parameterization
    mean_end = draw_block(
        ax, vector_x, mean_y, 29, 104, PALETTE["mean"],
        PALETTE["mean_edge"], segments = 4
    )
    variance_end = draw_block(
        ax, vector_x, variance_y, 29, 104, PALETTE["variance"],
        PALETTE["variance_edge"], segments = 4
    )
    draw_text(ax, 979, 191.5, "Mean\n" + r"$\mu$", 12,
              PALETTE["mean_edge"])
    draw_text(ax, 980, 535, "Variance", 10.5, PALETTE["variance_edge"])
    draw_text(ax, 980, 573, r"$\ell=\log\sigma^2$", 11,
              PALETTE["variance_edge"])
    points = [
        (mean_end, mean_y), (join_x, mean_y),
        (join_x, variance_y), (variance_end, variance_y)
    ]
    draw_line(ax, points)
    draw_arrow(ax, (join_x, cy), (1112, cy))


# ----------------------------------------------------------------------- #
# plot the latent vector and complete sampling relations
def plot_latent(ax, cy):

    edge = PALETTE["latent_edge"]
    end = draw_block(
        ax, 1112, cy, 31, 136, PALETTE["latent"], edge, segments = 5
    )
    draw_text(ax, 1129, 198, r"$z=\mu+e^{\frac{\ell}{2}}\odot\epsilon$",
              11)
    draw_text(ax, 1129, 240, r"$\epsilon\sim\mathcal{N}(0,I)$", 10.5)
    draw_text(ax, 1129, 468, "Latent", 11.5)
    draw_text(ax, 1129, 504, r"$z\in\mathbb{R}^{d}$", 12, edge)
    return end


# ----------------------------------------------------------------------- #
# plot the four transposed-convolution stages
def plot_decoder(ax, latent_end, cy):

    previous_end = latent_end
    stages = zip(DECODER_STAGES, DECODER_COLORS, DECODER_EDGES)
    for (x, height, width, depth), fill, edge in stages:
        draw_arrow(ax, (previous_end, cy), (x, cy))
        previous_end = draw_maps(
            ax, x, cy, height, width, fill, edge, depth
        )
    draw_arrow(ax, (previous_end, cy), (1710, cy))
    draw_group_label(
        ax, 1228, 1666, 526, "Convolutional decoder",
        PALETTE["decoder_edge"]
    )


# ----------------------------------------------------------------------- #
# plot the downstream clustering branch
def plot_clustering(ax):

    edge = PALETTE["latent_edge"]
    draw_arrow(ax, (1129, 532), (1129, 590), edge, dashed = True)
    draw_text(ax, 1129, 625, "Clustering", 12.5, edge, weight = "bold")


# ----------------------------------------------------------------------- #
# draw a residual unit repeated twice in one encoder stage
def draw_residual_stage(ax, x, cy, height, width, depth, index):

    edge = PALETTE["encoder_edge"]
    fill = ENCODER_COLORS[index - 1]
    end = draw_maps(ax, x, cy, height, width, fill, edge, depth)
    addition_x, radius = x + 105, 12
    draw_arrow(ax, (end + 2, cy), (addition_x - radius, cy))
    ax.add_patch(Circle(
        (addition_x, cy), radius, facecolor = "white", edgecolor = edge,
        linewidth = LINEWIDTHS["connection"], zorder = 5
    ))
    draw_text(ax, addition_x, cy - 0.4, "+", 12, edge)
    draw_shortcut(ax, x, cy, height, depth, addition_x, radius)
    draw_text(ax, x + 43, cy + 129, f"Stage {index}", 10.5)
    return addition_x + radius


# ----------------------------------------------------------------------- #
# draw the residual shortcut above the feature maps
def draw_shortcut(ax, x, cy, height, depth, addition_x, radius):

    start_x = x - 15
    peak_y = cy - (height + depth) / 2 - 60
    vertices = [
        (start_x, cy), (start_x, peak_y),
        (addition_x, peak_y), (addition_x, cy - radius)
    ]
    codes = [DrawingPath.MOVETO] + [DrawingPath.CURVE4] * 3
    path = DrawingPath(vertices, codes)
    draw_arrow(ax, None, None, PALETTE["encoder_edge"], path = path)


# ----------------------------------------------------------------------- #
# draw a pair of feature maps in the correct depth order
def draw_maps(ax, x, cy, height, width, fill, edge, depth = 12):

    # center the complete projected shape, including its slanted top
    front_cy = cy + depth / 2
    spacing = width + 12
    # the right slab is closer; paint all of its faces after the left slab
    draw_block(ax, x, front_cy, width, height, shade(fill, 0.12), edge,
               depth, zorder = 4)
    draw_block(ax, x + spacing, front_cy, width, height, fill, edge,
               depth, zorder = 5)
    return x + spacing + width + depth


# ----------------------------------------------------------------------- #
# draw the three faces of a shallow block
def draw_block(ax, x, cy, width, height, fill, edge, depth = 12,
               segments = 0, zorder = 4):

    top, bottom = cy - height / 2, cy + height / 2
    faces = [
        ([(x, top), (x + depth, top - depth),
          (x + width + depth, top - depth), (x + width, top)],
         0.52, 0.17, zorder),
        ([(x + width, top), (x + width + depth, top - depth),
          (x + width + depth, bottom - depth), (x + width, bottom)],
         0.12, -0.18, zorder + 0.1),
        ([(x, top), (x + width, top),
          (x + width, bottom), (x, bottom)],
         0.38, -0.05, zorder + 0.2)
    ]
    for vertices, light, dark, layer in faces:
        draw_gradient_face(
            ax, vertices, shade(fill, light), shade(fill, dark), edge,
            layer
        )
    for i in range(1, segments):
        y = top + height * i / segments
        ax.plot([x, x + width], [y, y], color = edge,
                linewidth = LINEWIDTHS["division"], zorder = zorder + 0.3)
    return x + width + depth


# ----------------------------------------------------------------------- #
# draw a smooth face using editable vector strips
def draw_gradient_face(ax, vertices, light, dark, edge, zorder):

    points = np.asarray(vertices, dtype = float)
    start_rgb = np.array(colors.to_rgb(light))
    end_rgb = np.array(colors.to_rgb(dark))
    for i in range(GRADIENT_STEPS):
        t0 = i / GRADIENT_STEPS
        t1 = min(1.0, (i + 1.03) / GRADIENT_STEPS)
        left0 = (1 - t0) * points[0] + t0 * points[3]
        right0 = (1 - t0) * points[1] + t0 * points[2]
        left1 = (1 - t1) * points[0] + t1 * points[3]
        right1 = (1 - t1) * points[1] + t1 * points[2]
        midpoint = (t0 + t1) / 2
        fill = (1 - midpoint) * start_rgb + midpoint * end_rgb
        # matching strokes and slight overlaps prevent PDF/SVG seams
        ax.add_patch(Polygon(
            [left0, right0, right1, left1], facecolor = fill,
            edgecolor = fill, linewidth = 0.35, antialiased = False,
            zorder = zorder
        ))
    ax.add_patch(Polygon(
        points, facecolor = "none", edgecolor = edge,
        linewidth = LINEWIDTHS["outline"], zorder = zorder + 0.01
    ))


# ----------------------------------------------------------------------- #
# mix a color with white or black
def shade(color, amount):

    rgb = np.array(colors.to_rgb(color))
    if amount >= 0:
        return tuple(rgb + (1 - rgb) * amount)
    return tuple(rgb * (1 + amount))


# ----------------------------------------------------------------------- #
# draw an unchanged flat footprint image
def draw_footprint(ax, image, x, y, side):

    ih, iw = image.shape[:2]
    scale = side / max(ih, iw)
    width, height = iw * scale, ih * scale
    left = x + (side - width) / 2
    top = y + (side - height) / 2
    ax.imshow(image, extent = (left, left + width, top + height, top),
              interpolation = "none", zorder = 4)
    ax.add_patch(Rectangle(
        (x, y), side, side, facecolor = "none", edgecolor = "#AAB3B9",
        linewidth = LINEWIDTHS["outline"], zorder = 6
    ))


# ----------------------------------------------------------------------- #
# draw a label
def draw_text(ax, x, y, value, size = 12, color = None,
              weight = "normal", ha = "center"):

    return ax.text(
        x, y, value, fontsize = size, color = color or PALETTE["ink"],
        weight = weight, ha = ha, va = "center", linespacing = 1.3,
        zorder = 8
    )


# ----------------------------------------------------------------------- #
# draw a connection arrow
def draw_arrow(ax, start, end, color = None, dashed = False, path = None):

    if path is None:
        position = {"posA": start, "posB": end}
    else:
        position = {"path": path}
    linestyle = (0, (4, 3)) if dashed else "-"
    ax.add_patch(FancyArrowPatch(
        **position, arrowstyle = "-|>", mutation_scale = 10.5,
        linewidth = LINEWIDTHS["connection"],
        color = color or PALETTE["line"], linestyle = linestyle,
        shrinkA = 0, shrinkB = 0, zorder = 2
    ))


# ----------------------------------------------------------------------- #
# draw an arrow through a sequence of points
def draw_polyline_arrow(ax, points):

    codes = [DrawingPath.MOVETO]
    codes += [DrawingPath.LINETO] * (len(points) - 1)
    draw_arrow(ax, None, None, path = DrawingPath(points, codes))


# ----------------------------------------------------------------------- #
# draw a connection line
def draw_line(ax, points, color = None):

    ax.plot(*zip(*points), color = color or PALETTE["line"],
            linewidth = LINEWIDTHS["connection"], zorder = 2)


# ----------------------------------------------------------------------- #
# draw a bracket and its centered module title
def draw_group_label(ax, start, end, y, label, color):

    points = [(start, y - 9), (start, y), (end, y), (end, y - 9)]
    draw_line(ax, points, color)
    draw_text(ax, (start + end) / 2, y + 38, label, 13, color, "bold")


# ----------------------------------------------------------------------- #
# check label boundaries and overlaps
def check_labels(fig):

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [label for ax in fig.axes for label in ax.texts]
    for i, label in enumerate(labels):
        extent = label.get_window_extent(renderer)
        if (extent.x0 < -1 or extent.y0 < -1
                or extent.x1 > fig.bbox.width + 1
                or extent.y1 > fig.bbox.height + 1):
            message = f"Label outside the figure: {label.get_text()}"
            raise ValueError(message)
        for other in labels[i + 1:]:
            if extent.overlaps(other.get_window_extent(renderer)):
                names = f"{label.get_text()} / {other.get_text()}"
                raise ValueError(f"Overlapping labels: {names}")


# ----------------------------------------------------------------------- #
# crop the unused vertical margins without resizing the figure contents
def get_content_bbox(fig, padding = 0.04):

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = []
    for ax in fig.axes:
        artists = [*ax.texts, *ax.patches, *ax.lines, *ax.images]
        for artist in artists:
            if not artist.get_visible():
                continue
            extent = artist.get_window_extent(renderer)
            if np.isfinite(extent.extents).all():
                bounds.append(extent)
    content = Bbox.union(bounds)
    pad = padding * fig.dpi
    bbox = Bbox.from_extents(
        0, content.y0 - pad, fig.bbox.width, content.y1 + pad
    )
    return bbox.transformed(fig.dpi_scale_trans.inverted())


# ----------------------------------------------------------------------- #
# export the PNG figure
def export_figure(fig, fp_dmp, dpi):

    fp_out = os.path.join(fp_dmp, "vae_structure.png")
    options = {"bbox_inches": get_content_bbox(fig), "pad_inches": 0}
    fig.savefig(fp_out, dpi = dpi, **options)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Plot ResNet-VAE")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    parser.add_argument("--uid", type = str, default = "OSM_W187134525",
                        help = "building UID without the file extension")
    parser.add_argument("--dpi", type = int, default = 600,
                        help = "PNG resolution")

    # validate the arguments and return
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file relative to this repository
    config = configparser.ConfigParser()
    config.read(os.path.join(FP_ROOT, "config.ini"), encoding = "utf-8")
    # parse the command line arguments
    args = parse_option(config)
    # main function
    main(config, args)
