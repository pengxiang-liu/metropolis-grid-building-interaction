# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script processes the center data and outputs as a geopackage file.
"""

import os
import configparser
import argparse
import json

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def create_center(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "center", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_web = os.path.join(fp_dir, "collection", "osm", "website")
    fp_dmp = os.path.join(fp_dir, "preparation", "geopackage")
    fp_out = os.path.join(fp_dmp, "center.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Geopackage data for center have already been prepared.")
        return
    
    # get the position data
    layers = []
    filenames = sorted([i for i in os.listdir(fp_web) if i.endswith(".json")])
    for i in tqdm(filenames):
        fp_pkg = os.path.join(fp_tmp, i.replace(".json", ".gpkg"))
        layers.append(fp_pkg)
        # calculate the center coordinates
        with open(os.path.join(fp_web, i), "r", encoding = "utf-8") as f:
            try:
                coords = get_coordinates(json.load(f))
                if not coords:
                    raise ValueError("No OSM node coordinates found.")
            except ValueError as e:
                raise ValueError(f"Invalid center data in {f.name}: {e}") from e
        x_coords, y_coords = zip(*coords)
        x = sum(x_coords) / len(x_coords)
        y = sum(y_coords) / len(y_coords)
        # create the point layer and store as a geopackage file
        attr = {"name": i, "lon": x, "lat": y}
        geom = QgsGeometry.fromPointXY(QgsPointXY(x, y))
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom([attr], [geom], wkb = "Point"), 
            fp_pkg, crs = "EPSG:4326"
        )
    
    # package the layers into a single geopackage file
    print("Packaging the data into a single geopackage file ...")
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:package"
    para = {"LAYERS": layers, "OUTPUT": fp_out, "OVERWRITE": True,
            "SAVE_STYLES": False, "SAVE_METADATA": False}
    processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# extract the coordinates from OSM node, way and relation data
def get_coordinates(data):

    if isinstance(data, dict):
        if "@lon" in data or "@lat" in data:
            try:
                x, y = float(data["@lon"]), float(data["@lat"])
                if not (-180 <= x <= 180 and -90 <= y <= 90):
                    raise ValueError("Coordinates out of range.")
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError("Invalid OSM node coordinates.") from e
            return [(x, y)]
        values = data.values()
    elif isinstance(data, list):
        values = data
    else:
        raise ValueError("Expected OSM node, way or relation data.")
    coords = []
    for value in values:
        coords.extend(get_coordinates(value))
    return coords


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    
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
    from pyqgistool import shutdown_qgis
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    try:
        # load providers
        qgis_app.initQgis()

        # load processing framework
        import processing
        from processing.core.Processing import Processing
        Processing.initialize()

        # import pyqgistool module
        import pyqgistool as pqt
        # import pandas after QGIS initialization
        import pandas as pd

        # main function
        create_center(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
