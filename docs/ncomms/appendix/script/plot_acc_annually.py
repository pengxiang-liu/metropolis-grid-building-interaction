# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports annual energy use scatter plots and signed bias boxplots.
"""

import os
import configparser
import argparse
import random
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageChops
from matplotlib.lines import Line2D
from matplotlib.ticker import (
    MaxNLocator, PercentFormatter, StrMethodFormatter
)


USE_STYLES = {
    "Residential": ("o", "#336DA3"),
    "Non-residential": ("s", "#B96234"),
}

CITY_COLORS = {
    "Chicago": "#336DA3", "London": "#167B70", "Los_Angeles": "#B96234",
    "Melbourne": "#725798", "New_York": "#497741", "Singapore": "#A54764",
}

USE_GROUPS = {
    label.casefold(): group
    for group, labels in {
        "Residential": (
            "RES", "Residential", "Residential only",
            "Multifamily Housing", "Single-Family Home",
            "Immeuble à logements multiples",
            "Residence Hall/Dormitory", "Residential Care Facility",
            "Senior Living Community", "Other - Lodging/Residential",
        ),
        "Non-residential": (
            "COM", "Commercial", "Non-residential", "Mixed Use",
            "Mixed Use Property", "Mixed Development", "Office", "Hotel",
            "Retail", "Retail Store", "K-12 School", "Adult Education",
            "Automobile Dealership", "Bank Branch", "College/University",
            "Convenience Store with Gas Station", "Courthouse",
            "Distribution Center",
            "Hospital (General Medical & Surgical)",
            "Laboratory", "Library",
            "Manufacturing/Industrial Plant", "Medical Office", "Museum",
            "Non-Refrigerated Warehouse", "Other - Education",
            "Other", "Other - Mall", "Other - Services",
            "Outpatient Rehabilitation/Physical Therapy", "Parking",
            "Performing Arts", "Police Station", "Pre-school/Daycare",
            "Refrigerated Warehouse",
            "Repair Services (Vehicle, Shoe, Locksmith, etc.)",
            "Self-Storage Facility", "Strip Mall", "Vehicle Dealership",
            "Vocational School", "Worship Facility",
        ),
    }.items()
    for label in labels
}


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_xls = os.path.join(fp_tab, "evaluate_accuracy.xlsx")
    fp_dmp = os.path.join(fp_dir, "figure")
    os.makedirs(fp_dmp, exist_ok = True)

    # select the same reference and estimated energy pairs for both plots
    city_data = {}
    with pd.ExcelFile(fp_xls) as excel_file:
        for city in CITY_COLORS:
            df = pd.read_excel(excel_file, sheet_name = city)
            city_data[city] = select_annual_sample(df)
    scatter = plot_acc_annually_scatter(city_data, fp_dmp)
    boxplot = plot_acc_annually_boxplot(city_data, fp_dmp)
    trim_annual_figures([scatter, boxplot])


# ----------------------------------------------------------------------- #
# sample finite pairs first, then apply the magnitude cutoff
def select_annual_sample(df):

    for column in ("benchmark (MWh)", "inference (MWh)"):
        df[column] = pd.to_numeric(df[column], errors = "coerce")
    valid = np.isfinite(df["benchmark (MWh)"]) & np.isfinite(df["inference (MWh)"])
    df = df.loc[valid]
    if df.empty:
        return df
    if len(df) > 500:
        idx = random.Random(42).sample(range(len(df)), 500)
        df = df.iloc[idx]
    magnitude = np.hypot(df["benchmark (MWh)"], df["inference (MWh)"])
    return df.loc[magnitude < np.percentile(magnitude, 98.5)]


# ----------------------------------------------------------------------- #
# crop both figures to their combined visible extent for aligned panels
def trim_annual_figures(paths):

    boxes = []
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            white = Image.new("RGB", rgb.size, "white")
            boxes.append(ImageChops.difference(rgb, white).getbbox())
    left, top, right, bottom = zip(*boxes)
    bounds = (min(left), min(top), max(right), max(bottom))
    for path in paths:
        with Image.open(path) as image:
            cropped = image.crop(bounds)
            dpi = image.info["dpi"]
        cropped.save(path, dpi = dpi)


# ----------------------------------------------------------------------- #
# create matching square panels and labels for both annual figures
def create_annual_figure(xlabel, ylabel, sharex = False):

    fig, axes = plt.subplots(3, 2, figsize = (145 / 25.4, 190 / 25.4),
                             sharex = sharex, layout = "none")
    fig.subplots_adjust(left = 0.105, right = 0.976, bottom = 0.076,
                        top = 0.977, wspace = 0.24, hspace = 0.155)
    fig.supxlabel(xlabel, y = 0.037, fontsize = 7)
    fig.supylabel(ylabel, x = 0.004, y = 0.53, fontsize = 7)
    return fig, axes


# ----------------------------------------------------------------------- #
# apply the common panel geometry, title and tick styles
def style_city_panel(ax, city):

    ax.set_box_aspect(1)
    ax.set_title(city.replace("_", " "), loc = "left", fontsize = 8,
                 fontweight = "bold", pad = 2)
    ax.tick_params(labelsize = 6, length = 2.5, pad = 2, width = 0.6,
                   color = "#808A92", bottom = True, labelbottom = True)
    for spine in ax.spines.values():
        spine.set_color("#A4ACB3")
        spine.set_linewidth(0.6)


# ----------------------------------------------------------------------- #
# export the annual energy use scatter plots for all cities
def plot_acc_annually_scatter(city_data, fp_dmp):

    fp_out = os.path.join(fp_dmp, "acc_annually_scatter.png")
    fig, axes = create_annual_figure("Reference energy use (MWh/year)",
                                     "Estimated energy use (MWh/year)")
    for ax, (city, color) in zip(axes.flat, CITY_COLORS.items()):
        plot_scatter(ax, city_data[city], city, color)
    fig.savefig(fp_out, dpi = 450)
    plt.close(fig)
    return fp_out


# ----------------------------------------------------------------------- #
# export the signed bias boxplots for all cities
def plot_acc_annually_boxplot(city_data, fp_dmp):

    fp_out = os.path.join(fp_dmp, "acc_annually_boxplot.png")
    fig, bias_axes = create_annual_figure("Signed bias (%)",
                                          "Construction period",
                                          sharex = True)
    for ax, city in zip(bias_axes.flat, CITY_COLORS):
        plot_boxplot(ax, city_data[city], city)
    limit = max(abs(x) for x in bias_axes.flat[0].get_xlim())
    bias_axes.flat[0].set_xlim(-limit, limit)
    handles = [
        Line2D([], [], linestyle = "none", marker = marker, color = color,
               markersize = 4, label = label)
        for label, (marker, color) in USE_STYLES.items()
    ]
    fig.legend(handles = handles, loc = "lower center",
               bbox_to_anchor = (0.5, 0.011), borderaxespad = 0,
               ncols = len(handles), frameon = False, fontsize = 6.5)

    # save the figure
    fig.savefig(fp_out, dpi = 450)
    plt.close(fig)
    return fp_out


# ----------------------------------------------------------------------- #
# plot reference and estimated annual energy use for one city
def plot_scatter(ax, df, city, color):

    style_city_panel(ax, city)
    if df.empty:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "No data below cutoff", transform = ax.transAxes,
                ha = "center", va = "center")
        return
    
    # calculate symmetric median absolute percentage error
    reference = df["benchmark (MWh)"].to_numpy()
    estimated = df["inference (MWh)"].to_numpy()
    mean = np.mean((reference, estimated), axis = 0)
    nz = mean != 0
    errors = np.abs(reference - estimated)[nz] / mean[nz]
    metric = (f"sMdAPE {np.median(errors):.2%}" if errors.size
              else "sMdAPE unavailable")

    # set the range of the axes
    min_val = min(reference.min(), estimated.min())
    max_val = max(reference.max(), estimated.max())

    # plot
    limits = (min_val * 0.95, max_val * 1.05)
    ax.set(xlim = limits, ylim = limits, aspect = "equal")
    ax.set_axisbelow(True)
    ax.grid(color = "#DFE4E8", linewidth = 0.5)
    ax.scatter(reference, estimated, marker = "o", s = 9, color = color,
               edgecolors = "none", alpha = 0.56)
    ax.plot(limits, limits, color = "#353C43", linestyle = "--",
            linewidth = 0.9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins = 4, integer = True))
        axis.set_major_formatter(StrMethodFormatter("{x:.1e}"))
    ax.text(0.04, 0.96, metric, fontsize = 6.5,
            transform = ax.transAxes, va = "top",
            bbox = dict(facecolor = "white", edgecolor = "none",
                        alpha = 0.9, pad = 2))


# ----------------------------------------------------------------------- #
# read the bounds of an exact year or a reported construction period
def year_bounds(label):

    if match := re.fullmatch(r"(\d{4})(?:\.0)?", label):
        year = int(match[1])
        return year, year
    if match := re.fullmatch(r"(\d{4})\s*[-–]\s*(\d{4})", label):
        return int(match[1]), int(match[2])
    if match := re.fullmatch(r"pre-(\d{4})", label):
        return -np.inf, int(match[1]) - 1
    if match := re.fullmatch(r"(\d{4})-onwards", label):
        return int(match[1]), np.inf
    return None


# ----------------------------------------------------------------------- #
# split consecutive decades into groups with similar sample counts
def balanced_cuts(counts):

    n = len(counts)
    groups = min(4, n)
    cumulative = np.r_[0, np.cumsum(counts)]
    target = cumulative[-1] / groups
    cost = np.full((groups + 1, n + 1), np.inf)
    cost[0, 0] = 0
    previous = np.zeros(cost.shape, dtype = int)
    for k in range(1, groups + 1):
        for end in range(k, n + 1):
            starts = np.arange(k - 1, end)
            sizes = cumulative[end] - cumulative[starts]
            candidates = cost[k - 1, starts] + (sizes - target) ** 2
            best = candidates.argmin()
            previous[k, end] = starts[best]
            cost[k, end] = candidates[best]
    cuts = [n]
    for k in range(groups, 0, -1):
        cuts.append(previous[k, cuts[-1]])
    return cuts[::-1]


# ----------------------------------------------------------------------- #
# assign each record to a construction period within its city
def construction_periods(years):

    labels = years.astype("string").str.strip().str.lower()
    # use band midpoints or the known boundary of an open-ended band
    decade_by_label = {}
    for label in labels.dropna().unique():
        bounds = year_bounds(label)
        if bounds is None:
            continue
        low, high = bounds
        if low == -np.inf:
            year = high
        elif high == np.inf:
            year = low
        else:
            year = (low + high) / 2
        decade_by_label[label] = int(10 * np.ceil(year / 10))
    decades = labels.map(decade_by_label)
    counts = decades.value_counts().sort_index()
    if counts.empty:
        return pd.Categorical(["All years"] * len(years),
                              categories = ["All years"], ordered = True)

    # choose group boundaries between complete decades
    cuts = balanced_cuts(counts.to_numpy())
    ends = counts.index.to_numpy(dtype = int)[np.array(cuts[1:]) - 1]
    if len(ends) == 1:
        periods = [f"{ends[0] - 9}-{ends[0]}"]
    else:
        # The first label names the inclusive decade endpoint.
        periods = [f"pre-{ends[0]}"]
        for left, right in zip(ends[:-2], ends[1:-1]):
            periods.append(f"{left + 1}-{right}")
        periods.append(f"{ends[-2] + 1}-2025")
    group_numbers = np.searchsorted(ends[:-1], counts.index)
    group_labels = np.array(periods)[group_numbers]
    result = decades.map(dict(zip(counts.index, group_labels)))
    return pd.Categorical(result, categories = periods, ordered = True)


# ----------------------------------------------------------------------- #
# plot signed bias by construction period and building use for one city
def plot_boxplot(ax, df, city):

    style_city_panel(ax, city)
    reference, estimated = df["benchmark (MWh)"], df["inference (MWh)"]
    denominator = np.maximum(reference, estimated)
    denominator = denominator.where(denominator != 0)
    bias = 100 * (estimated - reference) / denominator
    missing = pd.Series(index = df.index, dtype = "string")
    labels = df.get("use_type", df.get("use", missing)).astype("string")
    uses = labels.str.strip().str.casefold().map(USE_GROUPS)
    rows = df.loc[np.isfinite(bias) & uses.notna()]
    years = df.get("con_year", missing).loc[rows.index]
    periods = construction_periods(years)
    frame = pd.DataFrame({"period": periods, "use": uses.loc[rows.index],
                          "bias": bias.loc[rows.index]})
    frame = frame.dropna(subset = ["period"])

    ax.axvline(0, color = "#353C43", linestyle = "--", linewidth = 0.9)
    ax.set_axisbelow(True)
    ax.grid(axis = "x", color = "#DFE4E8", linewidth = 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins = 5, symmetric = True))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals = 0))
    if frame.empty:
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No valid data", transform = ax.transAxes,
                ha = "center", va = "center")
        return

    period_centers = np.arange(len(periods.categories))
    groups = frame.groupby("period", observed = True, sort = True)
    for y, (_, period) in zip(period_centers, groups):
        grouped = period.groupby("use")["bias"]
        present = [use for use in USE_STYLES if use in grouped.groups]
        for i, use in enumerate(present):
            position = y + (i - (len(present) - 1) / 2) * 0.30
            values = grouped.get_group(use).to_numpy()
            marker, color = USE_STYLES[use]
            line_style = dict(color = color, linewidth = 0.7)
            ax.boxplot(
                values, positions = [position], widths = 0.26,
                orientation = "horizontal", manage_ticks = False,
                patch_artist = True, whis = 1.5, showfliers = True,
                boxprops = dict(facecolor = color, edgecolor = color,
                                linewidth = 0.7, alpha = 0.55),
                whiskerprops = line_style, capprops = line_style,
                medianprops = line_style,
                flierprops = dict(marker = marker, markersize = 2,
                                  markerfacecolor = "none",
                                  markeredgecolor = color, markeredgewidth = 0.5)
            )
            ax.plot(np.median(values), position, marker = marker,
                    markersize = 4, color = color,
                    markeredgecolor = "white", markeredgewidth = 0.45,
                    zorder = 3)
    ax.set_yticks(period_centers, periods.categories)
    # keep box thickness consistent across cities
    center = period_centers.mean()
    ax.set_ylim(center + 2, center - 2)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # global settings
    plt.rc("font", family = "Arial")
    plt.rc("font", size = 7)

    # main function
    main(config, args)
