# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the power generation information.
"""

import os
import configparser
import argparse
from io import BytesIO

from tqdm import tqdm
from qgis.core import *


# ----------------------------------------------------------------------- #
# export power generators data
def main(config, args, processing, pqt):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    # set the path
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_box = os.path.join(config.get("path", ".tmp"), "sandbox", jnl, doc)
    fp_tmp = os.path.join(fp_box, "power")
    fp_dmp = os.path.join(fp_dir, "figure")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # process the city data
    df_cit = pd.read_csv(fp_cit)
    for city in tqdm(df_cit["city_ascii"].tolist()):
        process_city(processing, pqt, city, fp_dir, fp_tmp)
    
    # combine images
    combine_images(fp_tmp, fp_dmp)


# ----------------------------------------------------------------------- #
# process each city
def process_city(processing, pqt, city, fp_dir, fp_tmp):

    # set the path
    fp_qgz = os.path.join(fp_dir, "project", "power.qgz")
    fp_img = os.path.join(fp_tmp, f"{city}.png")
    if os.path.exists(fp_img):
        return

    # load the project
    project = QgsProject.instance()
    project.read(fp_qgz)
    # setting
    setting = QgsLayoutExporter.ImageExportSettings()
    setting.dpi = 300

    # export the layout
    for layout in project.layoutManager().layouts():
        layout_name = layout.name()
        if layout_name == city:
            # export the layout to image
            exporter = QgsLayoutExporter(layout)
            res = exporter.exportToImage(fp_img, setting)
            # check the result
            if res != QgsLayoutExporter.Success:
                print(f"Failed to export the layout for {city}!")


# ----------------------------------------------------------------------- #
# combine images
def combine_images(fp_tmp, fp_dmp):

    # set the path
    fp_out = os.path.join(fp_dmp, "power.png")

    # Reserve the last row for the legends.
    fig = plt.figure(figsize = (8.5, 12), constrained_layout = True)
    grid = fig.add_gridspec(
        5, 3, height_ratios = [1, 1, 1, 1, 0.43], wspace = 0.08, hspace = 0.07
    )
    for i, f in enumerate(sorted(os.listdir(fp_tmp))):
        city = f.split(".")[0].replace("_", " ")
        row, col = divmod(i, grid.ncols)
        ax = fig.add_subplot(grid[row, col])
        img = plt.imread(os.path.join(fp_tmp, f))
        ax.imshow(img)
        # adjust the layout
        ax.axis("off")
        ax.set_title(f"({chr(97 + i)}) {city}", fontsize = 10, 
                     fontweight = "bold")
    
    # set the legends for capacity, fuel and line voltage
    capacity_labels = [
        "< 10 MW", "10-100 MW", "100-500 MW", "500-1000 MW", "> 1000 MW"
    ]
    capacity_sizes = [4, 7, 10, 13, 16]
    capacity_handles = [
        matplotlib.lines.Line2D(
            [0], [0],
            marker = "o",
            linestyle = "None",
            markerfacecolor = "lightgray",
            markeredgecolor = "black",
            markeredgewidth = 0.6,
            color = "none",
            markersize = size,
            label = label
        )
        for size, label in zip(capacity_sizes, capacity_labels)
    ]
    fuel_colors = {
        "Coal": "#38383C", 
        "Gas": "#8255A4",
        "Waste": "#C97098", 
        "Oil": "#9A592D", 
        "Hydro": "#087B75",
        "Nuclear": "#AF343D", 
        "Biomass": "#709A3F",
        "Wind": "#45B9DE", 
        "Solar": "#F2B632",
        "Geothermal": "#D8C4B6", 
        "Cogeneration": "#D78143",
        "Storage": "#5276B5", 
        "Petcoke": "#665044",
        "Wave and tidal": "#38A899", 
        "Other": "#909090",
    }
    fuel_handles = [
        matplotlib.patches.Patch(
            facecolor = color,
            edgecolor = "black",
            linewidth = 0.45,
            label = fuel
        )
        for fuel, color in fuel_colors.items()
    ]
    # Match the voltage classes and colors in src/pipe/decorate/geodata/line.py.
    voltage_colors = {
        110: "#276A2B", 220: "#1F4386", 345: "#B96822",
        500: "#6F488B", 750: "#AA3A35",
    }
    voltage_handles = [
        matplotlib.lines.Line2D(
            [0, 1], [0, 0], color = color, linewidth = 1.4,
            label = f"{voltage} kV class"
        )
        for voltage, color in voltage_colors.items()
    ]

    # Inset the five left-aligned legend columns beneath the maps.
    column_count = len(capacity_handles)
    footer = grid[-1, :].subgridspec(
        3, column_count + 2,
        height_ratios = [1, 1, 2], width_ratios = [0.6] + [1] * column_count + [0.3]
    )
    for row, handles in enumerate([voltage_handles, capacity_handles, fuel_handles]):
        for col in range(column_count):
            start = col * len(handles) // column_count
            stop = (col + 1) * len(handles) // column_count
            ax = fig.add_subplot(footer[row, col + 1])
            ax.set_axis_off()
            ax.legend(
                handles = handles[start:stop], loc = "center left",
                frameon = False, fontsize = 8, handlelength = 2,
                handletextpad = 0.6, labelspacing = 0.45,
                borderpad = 0, borderaxespad = 0
            )
    
    # Crop the outer white margin from the rendered figure.
    dpi = 300
    with BytesIO() as buffer:
        fig.savefig(buffer, format = "png", dpi = dpi, facecolor = "white")
        with Image.open(buffer) as rendered:
            image = rendered.convert("RGB")
    bounds = ImageChops.invert(image).getbbox()
    image.crop(bounds).save(fp_out, dpi = (dpi, dpi))
    plt.close(fig)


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

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    from pyqgistool import shutdown_qgis
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    # load providers
    qgis_app.initQgis()

    try:
        # load processing framework
        import processing
        from processing.core.Processing import Processing
        Processing.initialize()
        # import pyqgistool module
        import pyqgistool as pqt
        # import pandas after QGIS initialization
        import pandas as pd
        # import plotting libraries after QGIS initialization
        import matplotlib
        import matplotlib.pyplot as plt
        from PIL import Image, ImageChops
        # import gdal and set error handler
        from osgeo import gdal
        gdal.PushErrorHandler("CPLQuietErrorHandler")
        # global settings
        plt.rc("font", family = "Arial")
        # main function
        main(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
