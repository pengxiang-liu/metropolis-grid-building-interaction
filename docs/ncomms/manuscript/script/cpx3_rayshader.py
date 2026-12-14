# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Plot the seasonal rayshader maps for panel a."""

import argparse
import configparser
import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from tempfile import NamedTemporaryFile
from tqdm import tqdm


SEASONS = ("Spring", "Summer", "Autumn", "Winter")
ENERGY_TYPES = ("GRID", "FUEL")
MAP_WIDTH, MAP_HEIGHT = 16, 9
TILE_GAP, CITY_GAP = 0.018, 0.055
TITLE_HEIGHT, SEASON_HEIGHT = 0.135, 0.115


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    fp_cit = Path(config.get("path", "misc"), "cities.csv")
    fp_tmp = Path(config.get("path", ".tmp"), "sandbox", args.jnl, args.doc,
                  "rayshader")
    fp_dmp = Path(config.get("path", "docs"), args.jnl, args.doc, "figure",
                  "cpx3_renovation", "rayshader")
    fp_dmp.mkdir(parents = True, exist_ok = True)
    fp_out = fp_dmp / "rayshader.png"

    df_cit = pd.read_csv(fp_cit).sort_values("index")
    cities = list(enumerate(df_cit.itertuples(index = False), start = 1))
    rows = [cities[:1], cities[1:2]]
    rows.extend(cities[i:i + 2] for i in range(2, len(cities), 2))

    fig = plt.figure(figsize = (5, 8.25))
    width, height = fig.get_size_inches()
    panel_widths = [(width - (len(row) - 1) * CITY_GAP) / len(row) for row in rows]
    tile_widths = [(panel_width - 3 * TILE_GAP) / 4 for panel_width in panel_widths]
    panel_heights = [TITLE_HEIGHT + 2 * w * MAP_HEIGHT / MAP_WIDTH + SEASON_HEIGHT
                     for w in tile_widths]
    row_gap = (height - sum(panel_heights)) / (len(rows) - 1)
    top = height
    for i, row in enumerate(tqdm(rows)):
        for col, (number, city) in enumerate(row):
            imagery = read_imagery(fp_tmp, city.city_ascii)
            left = col * (panel_widths[i] + CITY_GAP)
            plot_city(fig, imagery, city.city, number, left, top, tile_widths[i])
        top -= panel_heights[i] + row_gap

    with NamedTemporaryFile(dir = fp_dmp, suffix = ".png",
                            delete_on_close = False) as temp:
        staged = Path(temp.name)
        temp.close()
        fig.savefig(staged, dpi = 600, facecolor = "white")
        staged.replace(fp_out)
    plt.close(fig)


# ----------------------------------------------------------------------- #
# draw the city heading above its seasonal maps
def plot_city(fig, imagery, city, number, left, top, tile_width):

    width, height = fig.get_size_inches()
    tile_height = tile_width * MAP_HEIGHT / MAP_WIDTH
    panel_width = 4 * tile_width + 3 * TILE_GAP

    fig.text((left + 0.035) / width, top / height, f"a{number}", va = "top",
             fontsize = 7.5, fontweight = "bold")
    fig.text((left + panel_width / 2) / width, top / height, city,
             ha = "center", va = "top", fontsize = 8.25, fontweight = "bold")

    map_top = top - TITLE_HEIGHT
    season_y = (map_top - tile_height - SEASON_HEIGHT / 2) / height
    for col, season in enumerate(SEASONS):
        x = left + col * (tile_width + TILE_GAP)
        fig.text((x + tile_width / 2) / width, season_y, season,
                 ha = "center", va = "center")
        for row, energy in enumerate(ENERGY_TYPES):
            y = map_top - (row + 1) * tile_height - row * SEASON_HEIGHT
            ax = fig.add_axes([x / width, y / height,
                               tile_width / width, tile_height / height])
            ax.imshow(imagery[energy, season], interpolation = "bilinear")
            ax.axis("off")


# ----------------------------------------------------------------------- #
# load the eight layers from the shared city camera
def read_imagery(fp_tmp, city):

    imagery = {}
    for energy in ENERGY_TYPES:
        for season in SEASONS:
            fp_img = fp_tmp / city / f"{city} ({energy} {season.upper()}).png"
            img = cv.imread(str(fp_img), cv.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not read rayshader image {fp_img}")
            imagery[energy, season] = img
    return zoom_out_cropping(imagery)


# ----------------------------------------------------------------------- #
# extend one crop around the combined city outline
def zoom_out_cropping(imagery, factor = 0.05):

    edges = np.maximum.reduce([
        cv.Canny(cv.cvtColor(img, cv.COLOR_BGR2GRAY), 100, 200)
        for img in imagery.values()
    ])
    img_height, img_width = edges.shape
    x, y, w, h = cv.boundingRect(edges)
    if w == 0:
        w, h = img_width, img_height

    scale = int(np.ceil((1 + factor) * max(w / MAP_WIDTH, h / MAP_HEIGHT)))
    crop_width, crop_height = MAP_WIDTH * scale, MAP_HEIGHT * scale
    spare_x, spare_y = img_width - crop_width, img_height - crop_height
    left = int(np.clip(round(x + (w - crop_width) / 2),
                       min(0, spare_x), max(0, spare_x)))
    top = int(np.clip(round(y + (h - crop_height) / 2),
                      min(0, spare_y), max(0, spare_y)))
    right, bottom = left + crop_width, top + crop_height

    cropped = {}
    for key, img in imagery.items():
        img = img[max(0, top):bottom, max(0, left):right]
        img = cv.copyMakeBorder(img, max(0, -top), max(0, bottom - img_height),
                                max(0, -left), max(0, right - img_width),
                                cv.BORDER_REPLICATE)
        cropped[key] = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    return cropped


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
    plt.rc("font", family = "Arial", size = 6.5)
    main(config, parse_option())
