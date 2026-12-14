# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the terrain of the zone.
"""

import os
import sys
import argparse
import configparser

from qgis.core import *


# ----------------------------------------------------------------------- #
# create terrain
def create_terrain(config, args, processing):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    buffer = args.buffer
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ele = os.path.join(fp_dir, "collection", "elevation")
    fp_tif = os.path.join(fp_ele, "terrain.tif")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_zon = os.path.join(fp_dmp, "inputs", "building-geometry", "zone.shp")
    fp_sur = os.path.join(fp_dmp, "inputs", "building-geometry",
                          "surroundings.shp")
    fp_out = os.path.join(fp_dmp, "inputs", "topography", "terrain.tif")
    if not os.path.exists(os.path.dirname(fp_out)):
        os.makedirs(os.path.dirname(fp_out))

    # get buffered extent in meters
    extent = QgsRectangle()
    for f in [fp_zon, fp_sur]:
        layer = QgsVectorLayer(f, "temporary", "ogr")
        if not layer.isValid():
            raise ValueError(f"Invalid geometry layer: {f}")
        tr = QgsCoordinateTransform(
            layer.crs(), QgsCoordinateReferenceSystem("EPSG:3857"),
            QgsProject.instance()
        )
        extent.combineExtentWith(tr.transformBoundingBox(layer.extent()))
    extent.grow(buffer)
    # convert extent to the terrain CRS
    terrain = QgsRasterLayer(fp_tif, "terrain")
    tr = QgsCoordinateTransform(
        QgsCoordinateReferenceSystem("EPSG:3857"), terrain.crs(),
        QgsProject.instance()
    )
    extent = QgsReferencedRectangle(
        tr.transformBoundingBox(extent), terrain.crs()
    )

    # clip
    processing.run("gdal:cliprasterbyextent", {
        "INPUT": fp_tif,
        "PROJWIN": extent,
        "OVERCRS": False,
        "NODATA": None,
        "OPTIONS": None,
        "DATA_TYPE": 0,
        "EXTRA": "",
        "OUTPUT": fp_out
    })


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "typical",
                        help = "operating mode")
    parser.add_argument("--uid", type = str, default = "OSM_R3174704",
                        help = "unique identifier")
    parser.add_argument("--buffer", type = int, default = 100,
                        help = "buffer")
    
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

    # set path to qgis temporary folder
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
        # main function
        create_terrain(config, args, processing)
    finally:
        shutdown_qgis(qgis_app)
