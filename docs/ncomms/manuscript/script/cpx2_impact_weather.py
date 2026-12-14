# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot weekday correlations between weather and seasonal flexibility by city."""

import os
import configparser
import argparse
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime
from glob import glob
from io import BytesIO
from pathlib import Path
from matplotlib.transforms import blended_transform_factory
from PIL import Image, ImageChops
from tqdm import tqdm


# use a common resolution for the three figure panels
DPI = 300
TEMPERATURE_TILE = (680, 680)
RIGHT_WIDTH = 1938
WEATHER_HEIGHT = 960
TOTAL_HEIGHT = WEATHER_HEIGHT + 4 * TEMPERATURE_TILE[1]
SEASON_COLORS = {"cool": "#21668c", "heat": "#ac5125"}
MATH_FONT = "stix"

# Font sizes in points for the assembled manuscript figure.
TITLE_SIZE = 12.5
LABEL_SIZE = 10.5
TICK_SIZE = 8.5


# ----------------------------------------------------------------------- #
# plot weather correlations for the cooling and heating seasons
def main(config, args):

    fp_dir = os.path.join(config.get("path", "docs"), args.jnl, args.doc)
    fp_sgl, fp_pnl = output_dirs(config, args, "impact_weather")
    fp_out = os.path.join(fp_pnl, "impact_weather.png")
    params = {
        "temp_air": "air temperature",
        "relative_humidity": "relative humidity",
        "atmospheric_pressure": "atmospheric pressure",
        "ghi_infrared": "horizontal IR",
        "etr": "ETR-H",
        "etrn": "ETR-N",
        "dni": "direct normal irradiance",
        "dhi": "diffuse horizontal irradiance",
        "zenith_luminance": "zenith luminance",
        "wind_direction": "wind direction",
        "wind_speed": "wind speed",
        "opaque_sky_cover": "opaque sky cover",
        "visibility": "visibility",
        "ceiling_height": "ceiling height",
        "liquid_precipitation_depth": "liquid precipitation depth"
    }

    # calculate one Pearson coefficient per city, season and parameter
    corr = {"cool": [], "heat": []}
    for city, df in load_climate_data(config, fp_dir):
        for season in corr:
            matrix = df[[season, *params]].corr()
            corr[season].append(matrix.loc[season, list(params)])

    # draw the combined panel and individual figures
    panel = figure_canvas(RIGHT_WIDTH, WEATHER_HEIGHT)
    positions = [("cool", 0.655), ("heat", 0.255)]
    for index, (season, bottom) in enumerate(positions, start = 1):
        values = pd.DataFrame(corr[season])
        ax = panel.add_axes([0.086, bottom, 0.896, 0.270])
        plot_season(ax, values, params, season, index,
                    show_labels = index == 2)

        single = figure_canvas(RIGHT_WIDTH, 660)
        ax = single.add_axes([0.086, 0.45, 0.896, 0.41])
        plot_season(ax, values, params, season, index, show_labels = True)
        fp_png = os.path.join(fp_sgl, f"{season}ing.png")
        single.savefig(fp_png)
        plt.close(single)
    save_panel(panel, fp_out)
    plt.close(panel)


# ----------------------------------------------------------------------- #
# load weather and seasonal flexibility on simulated working days
def load_climate_data(config, fp_dir):

    fp_tab = os.path.join(fp_dir, "data", "tabular")
    fp_xls = os.path.join(fp_tab, "estimate_climate_factors.xlsx")
    with pd.ExcelFile(fp_xls) as excel_file:
        for city in tqdm(excel_file.sheet_names):
            weather = excel_file.parse(city, index_col = 0)
            fp_cit = os.path.join(config.get("path", "data"), city)
            fp_epw = os.path.join(fp_cit, "collection", "weather", f"{city}.epw")
            weekdays = simulation_weekdays(fp_epw)
            weather = weather.loc[weather.index.isin(weekdays)]
            yield city, weather.join(seasonal_flexibility(fp_cit))


# ----------------------------------------------------------------------- #
# get the zero-based row numbers for Monday to Friday in CEA's calendar
def simulation_weekdays(fp_epw):
    """Return zero-based weather rows for Monday to Friday in CEA's calendar."""
    # CEA uses the first EPW year for schedules. The timeline export relabels it.
    year = pd.read_csv(fp_epw, skiprows = 8, header = None, usecols = [0],
                       nrows = 1).iat[0, 0]
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq = "D")
    # CEA omits leap day before numbering the 365 weather rows.
    dates = dates[~((dates.month == 2) & (dates.day == 29))]
    return pd.RangeIndex(len(dates))[dates.dayofweek < 5]


# ----------------------------------------------------------------------- #
# sum daily mean flexibility by construction standard
def load_daily_flexibility(fp_agg):

    groups = {}
    for fp_csv in sorted(glob(os.path.join(fp_agg, "*.csv"))):
        fp_stm, _ = os.path.splitext(os.path.basename(fp_csv))
        use, vintage = fp_stm.rsplit("_", 1)
        prefix = "RES" if use == "residential" else "COM"
        standard = prefix + vintage[1:]
        loads = pd.read_csv(fp_csv, index_col = 0, parse_dates = True)
        excess = loads["GRID_excessive (MWh)"]
        efficient = loads["GRID_efficient (MWh)"]
        daily = ((excess - efficient) / 2000).resample("D").mean()
        groups[standard] = groups.get(standard, 0) + daily
    return pd.concat(groups, axis = 1)


# ----------------------------------------------------------------------- #
# select active dates, including seasons that cross the new year
def season_mask(dates, start, end):

    fmt = "%d|%m|%Y"
    start = datetime.strptime(f"{start}|2001", fmt).strftime("%m%d")
    end = datetime.strptime(f"{end}|2001", fmt).strftime("%m%d")
    if start <= end:
        return (dates >= start) & (dates <= end)
    return (dates >= start) | (dates <= end)


# ----------------------------------------------------------------------- #
# apply each construction type's season before summing its flexibility
def seasonal_flexibility(fp_cit):

    fp_std = os.path.join(
        fp_cit, "preparation", "architecture", "typical", "ARCHETYPES",
        "CONSTRUCTION", "CONSTRUCTION_TYPES.csv"
    )
    fp_agg = os.path.join(fp_cit, "estimation", "aggregation", "timeline")
    standards = pd.read_csv(fp_std, index_col = "const_type")
    daily = load_daily_flexibility(fp_agg)
    dates = daily.index.strftime("%m%d")

    # preserve missing values on days when no standard is active
    seasons = {}
    for season in ["cool", "heat"]:
        parts = []
        for standard in daily:
            start = standards.loc[standard, f"hvac_{season}_starts"]
            end = standards.loc[standard, f"hvac_{season}_ends"]
            if start == end == "00|00":
                continue
            mask = season_mask(dates, start, end)
            parts.append(daily[standard].where(mask))
        if parts:
            active = pd.concat(parts, axis = 1)
            total = active.sum(axis = 1, min_count = 1)
            # A sector contributes on days with a nonzero value in any standard.
            nonzero = active.fillna(0).ne(0)
            res = nonzero.filter(regex = "^RES").any(axis = 1)
            com = nonzero.filter(regex = "^COM").any(axis = 1)
            if res.any() and com.any():
                total = total.where(res & com)
            seasons[season] = total

    df = pd.DataFrame(seasons, index = daily.index)
    df = df.reindex(columns = ["cool", "heat"])
    df.index = df.index.dayofyear - 1
    return df


# ----------------------------------------------------------------------- #
# plot the weather correlations for one season
def plot_season(ax, values, params, season, index, show_labels):

    color = SEASON_COLORS[season]
    ax.boxplot(
        [values[col].dropna() for col in params], patch_artist = True,
        widths = 0.54, boxprops = dict(facecolor = color, alpha = 0.7),
        medianprops = dict(color = "#222222", linewidth = 1.2),
        flierprops = dict(marker = "o", markersize = 3,
                          markeredgecolor = color)
    )
    ax.set_title(f"b{index}) {season.capitalize()}ing season",
                 fontsize = TITLE_SIZE, fontweight = "bold")
    set_aligned_ylabel(ax, "Pearson $r$")
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_axisbelow(True)
    ax.grid(axis = "y", color = "0.86", linewidth = 0.6)
    ax.set_xticks(range(1, len(params) + 1), params.values(),
                  rotation = 26, ha = "right", rotation_mode = "anchor")
    ax.tick_params(length = 2, axis = "both")
    ax.tick_params(axis = "y", labelsize = 8.6)
    ax.tick_params(axis = "x", labelsize = TICK_SIZE, labelbottom = show_labels)


# ----------------------------------------------------------------------- #
# align the y-axis label relative to the canvas and the plotting area
def set_aligned_ylabel(ax, text):

    ax.set_ylabel(text, fontsize = 11.7, va = "center",
                  math_fontfamily = "custom")
    transform = blended_transform_factory(
        ax.figure.dpi_scale_trans, ax.transAxes
    )
    ax.yaxis.set_label_coords(0.08, 0.5, transform = transform)


# ----------------------------------------------------------------------- #
# create the output directories for individual and combined figures
def output_dirs(config, args, fp_grp):

    fp_rel = os.path.join(args.jnl, args.doc, "figure", "cpx2_analysis", fp_grp)
    fp_sgl = os.path.join(config.get("path", ".tmp"), "sandbox", fp_rel)
    fp_pnl = os.path.join(config.get("path", "docs"), fp_rel)
    os.makedirs(fp_sgl, exist_ok = True)
    os.makedirs(fp_pnl, exist_ok = True)
    # The attribute figure consumes these directories as Path objects.
    return Path(fp_sgl), Path(fp_pnl)


# ----------------------------------------------------------------------- #
# create a figure at the requested pixel dimensions
def figure_canvas(width, height):

    return plt.figure(figsize = (width / DPI, height / DPI), dpi = DPI,
                      facecolor = "white")


# ----------------------------------------------------------------------- #
# trim fully white rows and columns from the perimeter of an RGB panel
def crop_white_border(panel):
    return panel.crop(ImageChops.invert(panel).getbbox())


# ----------------------------------------------------------------------- #
# crop the combined panel to its visible content and scale it proportionally
def save_panel(fig, fp_out):

    with BytesIO() as buffer:
        fig.savefig(buffer, format = "png", facecolor = "white",
                    transparent = False, bbox_inches = "tight", pad_inches = 0.02,
                    dpi = 2 * DPI)
        buffer.seek(0)
        with Image.open(buffer) as source:
            panel = crop_white_border(source.convert("RGB"))
        height = round(panel.height * RIGHT_WIDTH / panel.width)
        panel = panel.resize((RIGHT_WIDTH, height), Image.Resampling.LANCZOS)
        panel.save(fp_out, dpi = (DPI, DPI))


# ----------------------------------------------------------------------- #
# assemble the figure tiles at their native resolution
def save_tile_grid(fp_lst, columns, tile_size, fp_out, footer = None):

    width, height = tile_size
    rows = (len(fp_lst) + columns - 1) // columns
    footer_height = footer.height if footer is not None else 0
    size = (columns * width, rows * height + footer_height)
    with Image.new("RGB", size, "white") as panel:
        for index, fp_png in enumerate(fp_lst):
            row, col = divmod(index, columns)
            with Image.open(fp_png) as tile:
                if tile.size != tile_size:
                    raise ValueError(
                        f"Expected {tile_size} pixels for {fp_png}, "
                        f"got {tile.size}"
                    )
                panel.paste(tile, (col * width, row * height))
        if footer is not None:
            panel.paste(footer, (0, rows * height))
        crop_white_border(panel).save(fp_out, dpi = (DPI, DPI))


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", default = "manuscript",
                        help = "document type")
    return parser.parse_args()


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read("config.ini")
    plt.switch_backend("Agg")
    plt.rc("font", family = "Arial", size = 9.5)
    plt.rc("mathtext", it = "Arial:italic")
    main(config, parse_option(config))
