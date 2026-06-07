# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the satellite imagery for the city.
"""

import os
import configparser
import argparse

from qgis.core import *


# ----------------------------------------------------------------------- #
# download satellite imagery
def downloader(config, args, processing, pqt):

    # get the arguments
    city = args.city
    spacing = int(args.spacing)
    ppm = int(args.ppm)  # pixel per meter
    mps = args.mps  # map service
    batch = args.batch  # zone IDs as batch for processing
    hv = f"{spacing}x{spacing}"
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_net = os.path.join(fp_dir, "collection", "boundary", "fishnet")
    fp_pkg = os.path.join(fp_net, f"fishnet_{hv}_crs3857.gpkg")
    fp_dmp = os.path.join(fp_dir, "collection", "imagery", mps)
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # load the layer and get the features
    vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    extent = {}
    for f in vlayer.getFeatures():
        if f["zone_id"] in batch:
            extent[f["zone_id"]] = f.geometry().boundingBox()
    
    # download the satellite imagery
    for zone_id, bbox in extent.items():
        fp_img = os.path.join(fp_dmp, f"{zone_id}.tif")
        pqt.export_basemap(
            bbox, fp_img, mps + " Satellite",
            h = spacing * ppm, w = spacing * ppm, s = 1.0
        )


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--ppm", type = int, default = 2,
                        help = "pixel per meter")
    parser.add_argument("--mps", type = str, default = "Google",
                        help = "map service provider")
    parser.add_argument("--batch", type = str, 
                        default = None, nargs = "+",
                        help = "zone IDs as batch for processing")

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

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    # load providers
    qgis_app.initQgis()

    # load processing framework
    import processing
    from processing.core.Processing import Processing
    Processing.initialize()

    # import pyqgistool module
    import pyqgistool as pqt

    # main function
    downloader(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()