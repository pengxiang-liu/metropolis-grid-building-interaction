# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Compare FLEXLAB measurements with CEA on calibration and holdout days.
"""

import os
import configparser
import argparse
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


COLORS = {
    "A": {"P": ("#8AB3CF", "#21618C"), "T": ("#82BEAE", "#187F6B")},
    "B": {"P": ("#E5B080", "#B76723"), "T": ("#B6A0CE", "#76539A")},
}


# ----------------------------------------------------------------------- #
# read the plotting table and export the combined manuscript figure
def main(config, args):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the paths
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_csv = os.path.join(fp_tab, "evaluate_response.csv")
    fp_dmp = os.path.join(fp_dir, "figure")
    fp_png = os.path.join(fp_dmp, "demand_response.png")

    # load the data and export the figure
    df = pd.read_csv(fp_csv)
    fig = plot_response(df)
    os.makedirs(fp_dmp, exist_ok = True)
    fig.savefig(fp_png, dpi = 600, facecolor = "white",
                bbox_inches = "tight", pad_inches = 0)
    plt.close(fig)
    print(f"Figure exported to {fp_png}")


# ----------------------------------------------------------------------- #
# compute absolute and range-normalized error only at measured observations
def error_metrics(measured, simulated):

    measured, simulated = np.asarray(measured), np.asarray(simulated)
    valid = np.isfinite(measured) & np.isfinite(simulated)
    measured, simulated = measured[valid], simulated[valid]
    mae = np.mean(abs(simulated - measured))
    span = np.ptp(measured)
    nmae = 100 * mae / span if span > 0 else np.nan
    return mae, nmae


# ----------------------------------------------------------------------- #
# draw the simulated curves over the measured curves for one day
def plot_day(axes, df):

    df = df.sort_values("hour_start")
    cell = df.cell.iloc[0]
    edges = np.r_[df.hour_start, df.hour_end.iloc[-1]]
    for ax, target, unit in zip(axes, ["P", "T"], ["kW", "C"]):
        measured = df[f"{target}_measured_{unit}"]
        simulated = df[f"{target}_CEA_{unit}"]
        mae, nmae = error_metrics(measured, simulated)
        # interpolate display gaps and use the nearest value at either end
        filled = measured.interpolate(limit_direction = "both")
        for values, color, style, order in zip(
            [filled, simulated], COLORS[cell][target], ["-", "--"], [2, 3]
        ):
            options = dict(color = color, linestyle = style,
                           linewidth = .9, zorder = order)
            if target == "P":
                ax.stairs(values, edges, baseline = None, **options)
            else:
                ax.plot(df.hour_end, values, **options)
        label = "kW" if target == "P" else "°C"
        relative = f"{nmae:.1f}%" if np.isfinite(nmae) else "n/a"
        ax.text(.04, .97, f"MAE {mae:.3f} {label}\nNMAE {relative}",
                transform = ax.transAxes, ha = "left", va = "top",
                fontsize = 5.5, linespacing = 1.35, zorder = 4,
                bbox = dict(facecolor = "white", edgecolor = "none",
                            alpha = .85, pad = .8))
        ax.set(xlim = (0, 24), xticks = [0, 6, 12, 18, 24])
        ax.grid(axis = "y", color = "#E5E5E5", linewidth = .35)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length = 2, width = .5, pad = 1.5)


# ----------------------------------------------------------------------- #
# arrange one cell by quantity (rows) and observation date (columns)
def plot_cell(fig, df, cell, row):

    dates = (df[["date", "split"]].drop_duplicates()
             .sort_values(["split", "date"]))
    bottom = [.755, .55] if row == 0 else [.275, .07]
    power = df[["P_measured_kW", "P_CEA_kW"]].to_numpy()
    temperature = df[["T_measured_C", "T_CEA_C"]].to_numpy()
    pmax = np.ceil(np.nanmax(power) * 1.2 * 5) / 5
    tmin = np.floor((np.nanmin(temperature) - .15) * 2) / 2
    tmax = np.ceil((np.nanmax(temperature) + .6) * 2) / 2
    for column, record in enumerate(dates.itertuples()):
        axes = [fig.add_axes([.085 + column * .232, y, .19, .15])
                for y in bottom]
        selected = df[df.date.eq(record.date)]
        plot_day(axes, selected)
        axes[0].set_ylim(0, pmax)
        axes[1].set_ylim(tmin, tmax)
        calibration = record.split == "calibration"
        kind = "Calibration" if calibration else "Validation"
        for ax in axes:
            ax.set_title(f"{kind} ({record.date})", loc = "left",
                         fontsize = 6.2, pad = 2, color = "#333333")
            if column != 0:
                ax.tick_params(labelleft = False)
            if record.split == "holdout":
                ax.set_facecolor("#F4F6F8")
        axes[1].set_xlabel("Local time (PDT)", fontsize = 6, labelpad = 2)
        if column == 0:
            axes[0].set_ylabel("Equivalent electrical\npower (kW)",
                               labelpad = 3)
            axes[1].set_ylabel("Indoor air temperature\n(°C)",
                               labelpad = 3)
    fig.text(.085, .94 if row == 0 else .46, f"FLEXLAB X1{cell}",
             fontsize = 8.5, fontweight = "bold", va = "center")


# ----------------------------------------------------------------------- #
# combine the two cells in one sixteen-panel appendix figure
def plot_response(df):

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 6.2, "axes.linewidth": .5,
        "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
    })
    fig = plt.figure(figsize = (159 / 25.4, 174 / 25.4),
                     facecolor = "white")
    for row, cell in enumerate(COLORS):
        plot_cell(fig, df[df.cell.eq(cell)], cell, row)
    handles = [
        Line2D([], [], color = color, linestyle = style, linewidth = 1,
               label = label)
        for color, style, label in [
            ("#999999", "-", "Measured"), ("#333333", "--", "Simulated")
        ]
    ]
    fig.legend(handles = handles, loc = "lower center", ncol = 2,
               bbox_to_anchor = (.5, 0), frameon = False,
               fontsize = 6.5, handlelength = 2.4, columnspacing = 1.5)
    return fig


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "appendix",
                        help = "document type")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    fp_cfg = "config.ini"
    config = configparser.ConfigParser()
    config.read(fp_cfg)

    # parse the arguments and run the main function
    args = parse_option(config)
    main(config, args)
