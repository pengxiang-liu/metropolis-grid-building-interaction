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
import json

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType
from tqdm import tqdm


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
    fp_dat = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_lyr, "complex.gpkg|layername=building_crs4326")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_zon = os.path.join(fp_dmp, "geodata", "shapefile", "zone.shp")
    fp_sur = os.path.join(fp_dmp, "geodata", "shapefile", "surroundings.shp")
    fp_out = os.path.join(fp_dmp, "geodata", "terrain", "dem.tif")
    if not os.path.exists(os.path.dirname(fp_out)):
        os.makedirs(os.path.dirname(fp_out))

    # get the info of uid's district and fid
    data = {}
    for n in ["train", "valid"]:
        with open(os.path.join(fp_dat, n + ".json"), "r") as f:
            data.update(json.load(f))
    if uid not in data.keys():
        raise ValueError(f"uid {uid} not found in the dataset!")

    # get the features of given uid
    vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    f_uid = vlayer.getFeature(int(data[uid]["fid"]))
    if not f_uid.attributeMap()["uid"] == uid:
        raise ValueError(f"uid {uid} not found in the layer!")
    
    # qgis distance-area tool
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # get features
    features = []
    for f in [fp_zon, fp_sur]:
        layer = QgsVectorLayer(f, "temporary", "ogr")
        features.extend(layer.getFeatures())
    # get coordinates range
    x_min, x_max, y_min, y_max = 180, -180, 90, -90
    for f in features:
        bbox = f.geometry().boundingBox()
        if bbox.xMinimum() < x_min:
            x_min = bbox.xMinimum()
        if bbox.xMaximum() > x_max:
            x_max = bbox.xMaximum()
        if bbox.yMinimum() < y_min:
            y_min = bbox.yMinimum()
        if bbox.yMaximum() > y_max:
            y_max = bbox.yMaximum()
    # get the extent
    pt_min = QgsPointXY(x_min, y_min)
    pt_max = QgsPointXY(x_max, y_max)
    pt_min_new = qda.computeSpheroidProject(pt_min, buffer, -135)
    pt_max_new = qda.computeSpheroidProject(pt_max, buffer, 45)
    extent = "{:.9f},{:.9f},{:.9f},{:.9f} [EPSG:4326]".format(
        pt_min_new.x(), pt_max_new.x(), pt_min_new.y(), pt_max_new.y()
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
# check if the point-2 is in the buffered range of point-1
def in_buffered_range(pt_1, pt_2, buffer, shape = "rectangle"):

    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    match shape:
        case "rectangle":
            pt_n = qda.computeSpheroidProject(pt_1, buffer, 0)  # north
            pt_e = qda.computeSpheroidProject(pt_1, buffer, 90)  # east
            pt_s = qda.computeSpheroidProject(pt_1, buffer, 180)  # south
            pt_w = qda.computeSpheroidProject(pt_1, buffer, 270)  # west
            x_min, y_min = pt_w.x(), pt_s.y()
            x_max, y_max = pt_e.x(), pt_n.y()
            x, y = pt_2.x(), pt_2.y()
            return x_min <= x <= x_max and y_min <= y <= y_max
        case "circle":
            return qda.measureLine(pt_1, pt_2) <= buffer
        case _:
            return False


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "baseline",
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

    # set path to qgis temporary folder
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

    # main function
    create_terrain(config, args, processing)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()