# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot weekday seasonal load flexibility against outdoor temperature by city."""

import os
import configparser
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats
from cpx2_impact_weather import (
    RIGHT_WIDTH, SEASON_COLORS, TEMPERATURE_TILE, TITLE_SIZE, figure_canvas,
    load_climate_data, output_dirs, parse_option, save_panel
)

FIT_KEY_COLOR = "#4a5861"
AXIS_COLOR = "#7e8b93"
SEASONS = {"cool": ("Cooling", "o"), "heat": ("Heating", "x")}
X_LABEL = "Outdoor temperature (°C)"
Y_LABEL = "Load flexibility (GWh)"


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_sgl, fp_pnl = output_dirs(config, args, "impact_temperature")
    cities = load_climate_data(config, fp_dir)
    cities = sorted(cities, key = lambda item: item[0])

    if not cities:
        raise ValueError("No cities available for the temperature figure")
    columns = 3
    rows = (len(cities) + columns - 1) // columns
    row_height = 656
    fig = figure_canvas(RIGHT_WIDTH, rows * row_height)
    axes = fig.subplots(rows, columns, squeeze = False)
    left, right = 0.085, 0.982
    # Keep the outer margins the same physical size as in the four-row figure.
    margin_scale = 4 / rows
    top = 1 - 0.055 * margin_scale
    bottom = 0.095 * margin_scale
    fig.subplots_adjust(left = left, right = right, top = top, bottom = bottom,
                        wspace = 0.24, hspace = 0.49)

    for index, (city, df) in enumerate(cities, start = 1):
        fp_png = os.path.join(fp_sgl, f"{city}.png")
        plot(df, city, fp_png, index, panel_ax = axes.flat[index - 1])
    for ax in axes.flat[len(cities):]:
        ax.remove()

    fig.supxlabel(X_LABEL, x = (left + right) / 2, y = 0.048 * margin_scale,
                  fontsize = 11.7)
    fig.supylabel(Y_LABEL, x = 0.006, y = (top + bottom) / 2, fontsize = 11.7)
    add_legend(fig, SEASONS)
    fp_out = os.path.join(fp_pnl, "impact_temperature.png")
    save_panel(fig, fp_out)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# screen daily flexibility against the temperature trend for one city and season
def filter_outliers(sample, season, *, threshold = 2.5):
    """Keep finite points within threshold scaled MADs of the median residual."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    sample = sample.loc[np.isfinite(sample["temp_air"]) & np.isfinite(sample[season])]
    if len(sample) < 10:
        return sample

    x = sample["temp_air"].to_numpy(dtype = float)
    y = sample[season].to_numpy(dtype = float)
    x = x - np.median(x)
    slope = stats.theilslopes(y, x).slope if np.ptp(x) > 0 else 0.0
    residuals = y - slope * x
    deviations = np.abs(residuals - np.median(residuals))
    scale = stats.median_abs_deviation(residuals, scale = "normal")
    # Allow for roundoff when most points lie exactly on the trend.
    tolerance = 8 * np.finfo(float).eps * (np.abs(y) + np.abs(slope * x))
    return sample.loc[deviations <= threshold * scale + tolerance]


# ----------------------------------------------------------------------- #
# select active days in the seasonal temperature range before sampling
def sample_days(df, season):

    if season == "heat":
        days = df["temp_air"].between(-5, 20)
    else:
        days = df["temp_air"].between(16, 32)
    sample = df.loc[days & (df[season] > 1e-2), ["temp_air", season]]
    sample = filter_outliers(sample, season)
    if len(sample) > 80:
        sample = sample.sample(n = 80, random_state = 42)
    return sample


# ----------------------------------------------------------------------- #
# plot the fitted mean and its 99% confidence band
def plot_fit(ax, x, y, color):

    slope, intercept = np.polyfit(x, y, 1)
    x_fit = np.linspace(x.min(), x.max(), 100)
    y_fit = slope * x_fit + intercept
    residuals = y - (slope * x + intercept)
    se = np.sqrt(np.sum(residuals ** 2) / (len(x) - 2))
    sxx = np.sum((x - x.mean()) ** 2)
    error = stats.t.ppf(0.995, len(x) - 2) * se * np.sqrt(
        1 / len(x) + (x_fit - x.mean()) ** 2 / sxx
    )
    ax.plot(x_fit, y_fit, color = color, linewidth = 1.5, zorder = 3)
    ax.fill_between(x_fit, y_fit - error, y_fit + error, color = color,
                    alpha = 0.15, linewidth = 0, zorder = 1)
    return slope


# ----------------------------------------------------------------------- #
# format the slope for display, using a minus sign for negative values
def format_slope(slope):
    if 0 < abs(slope) < 0.0005:
        value = np.format_float_positional(
            slope, precision = 2, fractional = False, trim = "-", 
            sign = True
        )
    else:
        value = f"{slope:+.3f}"
    return value.replace("-", "−")


# ----------------------------------------------------------------------- #
# draw the city heading, seasonal estimates and sampled days
def draw_city(ax, city, index, samples):

    ax.set_title(f"c{index}) {city.replace('_', ' ')}", y = 1, pad = 18.5,
                 fontsize = TITLE_SIZE, weight = "bold")

    slope_style = dict(fontsize = 9.1)
    estimates = [(0, TextArea("β", textprops = slope_style))] if samples else []
    for season_index, (season, (_, marker)) in enumerate(SEASONS.items()):
        if season not in samples:
            continue
        sample = samples[season]
        x = sample["temp_air"].to_numpy()
        y = sample[season].to_numpy()
        color = SEASON_COLORS[season]
        ax.scatter(x, y, s = 8.5, marker = marker, color = color, zorder = 2,
                   linewidths = 0 if season == "cool" else 0.72,
                   alpha = 0.41 if season == "cool" else 0.62)
        value = "—"
        if len(x) >= 3 and x.min() != x.max():
            value = format_slope(plot_fit(ax, x, y, color))
        symbol = DrawingArea(6, 7)
        symbol.add_artist(Line2D([3], [3.2], marker = marker, markersize = 4,
                                 color = color, linestyle = "none",
                                 markeredgewidth = 0 if marker == "o" else 1))
        number = TextArea(value, textprops = slope_style)
        entry = HPacker(children = [symbol, number], align = "baseline",
                        pad = 0, sep = 2)
        estimates.append((12 + 48 * season_index, entry))

    # Align β and each season's estimate in fixed columns from the y-axis.
    for offset, entry in estimates:
        ax.add_artist(AnnotationBbox(
            entry, (0, 1), xycoords = "axes fraction", xybox = (offset, 2.5),
            boxcoords = "offset points", box_alignment = (0, 0),
            frameon = False, pad = 0, annotation_clip = False
        ))

    ax.spines[:].set_visible(True)
    ax.tick_params(length = 2.4, width = 0.6, pad = 2.5, labelsize = 8.6,
                   color = AXIS_COLOR)
    ax.set_axisbelow(True)
    ax.grid(axis = "y", color = "#e3e8eb", linewidth = 0.5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins = 5, steps = [1, 2, 2.5, 5, 10]))


# ----------------------------------------------------------------------- #
# center the shared legend below the x-axis title
def add_legend(fig, seasons, *, compact = False, show_fit = True):

    if compact:
        fontsize, handlelength, columnspacing = 6.2, 0.8, 0.3
        fit_label = "Fit (99% CI)"
    else:
        fontsize, handlelength, columnspacing = 9.6, 1.35, 1.0
        fit_label = "Mean fit and 99% CI"
    handles, labels = [], []
    for season in seasons:
        label, marker = SEASONS[season]
        handles.append(Line2D(
            [], [], marker = marker, markersize = 5,
            color = SEASON_COLORS[season], linestyle = "none",
            markeredgewidth = 0 if marker == "o" else 1.15
        ))
        labels.append(label)
    if show_fit:
        handles.append((
            Patch(facecolor = FIT_KEY_COLOR, edgecolor = "none", alpha = 0.17),
            Line2D([], [], color = FIT_KEY_COLOR, linewidth = 1.25)
        ))
        labels.append(fit_label)
    if seasons:
        handles.append(Line2D(
            [], [], marker = r"$\beta$", markersize = fontsize,
            color = plt.rcParams["text.color"], linestyle = "none",
            markeredgewidth = 0
        ))
        labels.append("Slope (GWh/°C)")
    if handles:
        fig.legend(
            handles, labels, handler_map = {tuple: HandlerTuple(ndivide = 1)},
            loc = "lower center", ncol = len(handles),
            handlelength = handlelength, handletextpad = 0.3,
            columnspacing = columnspacing, fontsize = fontsize
        )


# ----------------------------------------------------------------------- #
# draw each city's samples in its standalone figure and in the panel
def plot(df, city, fp_png, index, panel_ax = None):

    df = df.loc[df["temp_air"].between(-5, 35)]
    samples = {}
    for season in SEASONS:
        sample = sample_days(df, season)
        if not sample.empty:
            samples[season] = sample

    if panel_ax is not None:
        draw_city(panel_ax, city, index, samples)
    fig = figure_canvas(*TEMPERATURE_TILE)
    ax = fig.add_axes([0.194, 0.293, 0.781, 0.510])
    draw_city(ax, city, index, samples)
    ax.set_xlabel(X_LABEL, fontsize = 9.6, labelpad = 2)
    ax.set_ylabel(Y_LABEL, fontsize = 9.6, labelpad = 2)
    add_legend(fig, samples, compact = True, show_fit = bool(ax.lines))
    fig.savefig(fp_png)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read("config.ini")
    plt.switch_backend("Agg")
    plt.rc("font", family = "Arial", size = 9.5)
    main(config, parse_option(config))
