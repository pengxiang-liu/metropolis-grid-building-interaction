# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the comparison of hourly electricity load data.
"""

import os
import configparser
import argparse
import calendar
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt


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
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # set the global settings
    cities = ["Hong_Kong"]
    # read the data and plot
    with pd.ExcelFile(fp_xls) as excel_file:
        sheet_names = excel_file.sheet_names
        for city in cities:
            assert city in sheet_names, f"{city} not found in the file."
            df = pd.read_excel(excel_file, sheet_name = city)
            df["time"] = pd.to_datetime(df["index"])
            plot_hkust_calendar_heatmap(df, fp_dmp)
            plot_hkust_typical_days(df, fp_dmp)


# ----------------------------------------------------------------------- #
# plot the calendar heatmap of daily mean error
def plot_hkust_calendar_heatmap(df, fp_dmp):

    # set the path
    fp_out = os.path.join(fp_dmp, "hkust_calendar_heatmap.png")

    year = 2023
    date = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq = "D")
    daily_err = hkust_daily_error(df).reindex(date)
    valid_err = daily_err.dropna()
    if len(valid_err) == 0:
        return

    # set the color map and normalization
    vmin, vmax = 0, np.ceil(np.max(valid_err))
    if vmax <= vmin:
        vmax = vmin + 1
    cmap = mpl.colormaps["GnBu"].copy()
    cmap.set_bad(color = "white")
    norm = mpl.colors.Normalize(vmin = vmin, vmax = vmax)

    # create the calendar matrix
    cal = calendar.Calendar(firstweekday = 0)
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    # create the figure
    fig, axes = plt.subplots(4, 3, figsize = (159 / 25.4, 185 / 25.4),
                             constrained_layout = True)
    fig.get_layout_engine().set(w_pad = 1 / 25.4, h_pad = 1 / 25.4,
                                wspace = 0, hspace = 0)
    for month, ax in enumerate(axes.flat, start = 1):
        weeks = cal.monthdayscalendar(year, month)
        while len(weeks) < 6:
            weeks.append([0] * 7)
        # create the matrix for the month
        matrix = np.full((6, 7), np.nan)
        for r, week in enumerate(weeks):
            for c, day in enumerate(week):
                if day == 0:
                    continue
                d = pd.Timestamp(year = year, month = month, day = day)
                matrix[r, c] = daily_err[d]
        # plot the matrix
        ax.imshow(matrix, cmap = cmap, norm = norm, aspect = "auto")
        ax.set_title(calendar.month_name[month], fontsize = 7,
                     fontweight = "bold", pad = 2)
        ax.set_xticks(range(7))
        ax.set_xticklabels(weekdays, fontsize = 5.5)
        ax.set_yticks(range(6), labels = range(1, 7), fontsize = 5.5)
        ax.tick_params(axis = "y", labelleft = ax.get_subplotspec().is_first_col())
        ax.tick_params(length = 0, pad = 2)
        ax.set_xlim(-0.5, 6.5)
        ax.set_ylim(5.5, -0.5)
        ax.set_xticks(np.arange(-0.5, 7, 1), minor = True)
        ax.set_yticks(np.arange(-0.5, 6, 1), minor = True)
        ax.grid(which = "minor", color = "white", linestyle = "-", 
                linewidth = 0.5)
        ax.tick_params(which = "minor", bottom = False, left = False)
        # add the day numbers and error values to the matrix
        for r, week in enumerate(weeks):
            for c, day in enumerate(week):
                if day == 0:
                    continue
                value = matrix[r, c]
                ax.text(c - 0.42, r - 0.35, str(day), ha = "left", 
                        va = "top", fontsize = 4.2, color = "black")
                if not np.isnan(value):
                    ax.text(c, r + 0.16, f"{value:.1f}%",
                            ha = "center", va = "center", fontsize = 5.5,
                            color = "black")

    fig.supylabel("Week of month", fontsize = 6.5)
    axes[-1, 1].set_xlabel("Day of week", fontsize = 6.5, labelpad = 2)

    # add the color bar
    sm = mpl.cm.ScalarMappable(cmap = cmap, norm = norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax = axes.ravel().tolist(), orientation = "horizontal",
                        shrink = 0.65, aspect = 40, pad = 0.02)
    cbar.set_label("Daily mean relative error (%)", fontsize = 6.5, labelpad = 2)
    cbar.ax.tick_params(labelsize = 5.5, length = 2, pad = 2)
    # add the title
    fig.suptitle(
        "Daily relative error in hourly electricity consumption (2023)",
        fontsize = 8.5, fontweight = "bold"
    )
    
    # save the figure
    # plt.show()
    plt.savefig(fp_out, dpi = 300, bbox_inches = "tight", pad_inches = 0.01)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# plot the comparison of typical days in each season
def plot_hkust_typical_days(df, fp_dmp):

    # set the path
    fp_out = os.path.join(fp_dmp, "hkust_typical_days.png")
    # set the seasonal days
    seasonal_days = select_hkust_typical_days(df)
    # set the colors
    color_real = "#8E7FB8"
    color_calc = "#A2C9AE"

    hourly = df.set_index("time").sort_index()
    
    # create the figure
    fig, axs = plt.subplots(
        4, 1, figsize = (159 / 25.4, 185 / 25.4), sharex = True,
        constrained_layout = True
    )
    for ax, (season, date) in zip(axs, seasonal_days.items()):
        day = hourly.loc[hourly.index.normalize() == date]
        v_real = day["real (kWh)"]
        v_calc = day["calc (kWh)"]
        x = day.index.hour
        ax.bar(x - 0.18, v_real, width = 0.36, label = "Meter data",
               color = color_real, edgecolor = "black", linewidth = 0.5)
        ax.bar(x + 0.18, v_calc, width = 0.36, label = "Calculated data", 
               color = color_calc, edgecolor = "black", linewidth = 0.5)
        ax.set_title(f"{season} ({day.index[0]:%d %B %Y})", fontsize = 7,
                     fontweight = "bold", pad = 2)
        ax.set_ylabel("Electricity consumption (kWh)", fontsize = 6.5)
        ax.tick_params(labelsize = 6, length = 2.5, pad = 2)
        ax.legend(fontsize = 6, loc = "upper left")
        ax.ticklabel_format(axis = "y", style = "sci", scilimits = (0, 0))
        ax.yaxis.get_offset_text().set_fontsize(6)
    hours = range(24)
    axs[-1].set_xticks(hours, labels = [f"{h:02d}" for h in hours])
    axs[-1].set_xlim(-0.6, 23.6)
    axs[-1].set_xlabel("Hong Kong time, UTC+8", fontsize = 6.5)
    fig.suptitle("Seasonal comparison of hourly energy consumption", 
                 fontsize = 8.5, fontweight = "bold")
    
    # save the figure
    # plt.show()
    plt.savefig(fp_out, dpi = 300, bbox_inches = "tight", pad_inches = 0.01)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# select four days three months apart with the smallest total error
def select_hkust_typical_days(df):

    daily_err = hkust_daily_error(df)
    dates = daily_err.index
    groups = daily_err.groupby([dates.year, dates.month % 3, dates.day])
    best = groups.sum(min_count = 4).idxmin()

    # order the four seasons starting in March
    selected = groups.get_group(best).index
    ordered = sorted(selected, key = lambda date: (date.month - 3) % 12)
    return dict(zip(("Spring", "Summer", "Autumn", "Winter"), ordered))


# ----------------------------------------------------------------------- #
# compute the daily mean symmetric relative error
def hkust_daily_error(df):

    real, calc = df["real (kWh)"], df["calc (kWh)"]
    mean = (real + calc) / 2
    err = ((real - calc).abs() / mean * 100).round(2)
    return err.where(err.between(0, 100)).groupby(df["time"].dt.normalize()).mean()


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
    plt.rc('font', size = 10)

    # main function
    main(config, args)
