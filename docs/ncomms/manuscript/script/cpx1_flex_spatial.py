# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the spatial distribution of flexibility resources for 
the studied cities.
"""

import os
import configparser
import argparse

from tqdm import tqdm
from qgis.core import *


# ----------------------------------------------------------------------- #
# main function
def main(config, args, processing, pqt):

    # get the arguments
    jnl, doc = args.jnl, args.doc
    dpi = args.dpi
    # set the path
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "docs"), jnl, doc)
    fp_box = os.path.join(config.get("path", ".tmp"), "sandbox", jnl, doc)
    fp_cpx = os.path.join(fp_dir, "figure", "cpx1_world")
    fp_dmp = os.path.join(fp_cpx, "flex_spatial")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # process the city data
    df_cit = pd.read_csv(fp_cit)
    for city in tqdm(df_cit["city_ascii"].tolist()):
        process_city(processing, pqt, city, fp_dir, fp_dmp, dpi)


# ----------------------------------------------------------------------- #
# process each city
def process_city(processing, pqt, city, fp_dir, fp_dmp, dpi):

    # set the path
    fp_qgz = os.path.join(fp_dir, "project", "heatmap.qgz")
    fp_img = os.path.join(fp_dmp, f"{city}.png")

    # load the project
    project = QgsProject.instance()
    project.read(fp_qgz)
    # setting
    setting = QgsLayoutExporter.ImageExportSettings()
    setting.dpi = dpi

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
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--jnl", type = str, default = "ncomms",
                        help = "journal title")
    parser.add_argument("--doc", type = str, default = "manuscript",
                        help = "document type")
    parser.add_argument("--dpi", type = int, default = 300,
                        help = "PNG resolution")
    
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
        # import matplotlib after QGIS initialization
        import matplotlib.pyplot as plt
        # import gdal and set error handler
        from osgeo import gdal
        gdal.PushErrorHandler("CPLQuietErrorHandler")
        # global settings
        plt.rc("font", family = "Arial")
        # main function
        main(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)