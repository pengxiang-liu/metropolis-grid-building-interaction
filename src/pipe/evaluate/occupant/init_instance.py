# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script conducts the sensitivity analysis for occupant behavior.
"""

import os
import argparse
import configparser
import yaml

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# initialize the instance for sensitivity analysis
def init_instance(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tec = os.path.join(fp_dir, "preparation", "architecture", "baseline")
    fp_ctr = os.path.join(fp_dir, "preparation", "geopackage", "center.gpkg")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_tif = os.path.join(fp_dir, "collection", "elevation", "terrain.tif")
    fp_prj = os.path.join(fp_dir, "evaluation", "occupant")
    fp_ins = os.path.join(fp_prj, "instance")
    fp_geo = os.path.join(fp_ins, "geodata")
    fp_yml = os.path.join(fp_ins, "workflow.yml")
    for f in [fp_prj, fp_ins, fp_geo]:
        if not os.path.exists(f):
            os.makedirs(f)

    # read the center points
    layer = QgsVectorLayer(fp_ctr, "center", "ogr")
    f = layer.getFeature(1)
    p = pqt.convert_to_crs3857(f.geometry(), "EPSG:4326")
    p = p.asPoint()

    # create the shapefile, terrain and typology for the instance
    create_shapefile(processing, pqt, fp_geo, p)
    create_terrain(processing, pqt, fp_tif, fp_geo, p)
    create_typology(fp_geo)


# ----------------------------------------------------------------------- #
# create shapefile
def create_shapefile(processing, pqt, fp_geo, p, h = 40, w = 100):

    # set the path
    fp_exp = os.path.join(fp_geo, "shapefile")
    if not os.path.exists(fp_exp):
        os.makedirs(fp_exp)

    # create the distance area object
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # create the zone geometry
    layer = QgsVectorLayer("Polygon", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "Name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "floors_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "REFERENCE", type = QMetaType.Type.QString, len = 250),
    ])
    # set attribute and geometry
    xmin, xmax = p.x() - w / 2, p.x() + w / 2
    ymin, ymax = p.y() - h / 2, p.y() + h / 2
    rect = QgsGeometry.fromRect(QgsRectangle(xmin, ymin, xmax, ymax))
    geom = pqt.convert_to_crs4326(rect, "EPSG:3857")
    attr = ["B00001", 6, 0, 18, 0, "User - Input"]
    # update features
    feat = QgsFeature()
    feat.setGeometry(geom)
    feat.setAttributes(attr)
    layer.dataProvider().addFeature(feat)
    layer.commitChanges()
    # export
    pqt.layer_to_shapefile(layer, os.path.join(fp_exp, "zone.shp"))

    # create the surroundings geometry
    layer = QgsVectorLayer("Polygon", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "Name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "REFERENCE", type = QMetaType.Type.QString, len = 250),
    ])
    # set attribute and geometry
    x, y = p.x(), p.y() + h / 2 + 20
    xmin, xmax = x - 10, x + 10
    ymin, ymax = y - 10, y + 10
    rect = QgsGeometry.fromRect(QgsRectangle(xmin, ymin, xmax, ymax))
    geom = pqt.convert_to_crs4326(rect, "EPSG:3857")
    attr = ["B00002", 1, 3, "User - Input"]
    # update features
    feat = QgsFeature()
    feat.setGeometry(geom)
    feat.setAttributes(attr)
    layer.dataProvider().addFeature(feat)
    layer.commitChanges()
    # export
    pqt.layer_to_shapefile(layer, os.path.join(fp_exp, "surroundings.shp"))

    # create the street geometry
    layer = QgsVectorLayer("LineString", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "Name", type = QMetaType.Type.QString, len = 250),
    ])
    # set attribute and geometry
    xmin, xmax = p.x() - w / 2 - 5, p.x() + w / 2 + 5
    ymin, ymax = p.y() - h / 2 - 5, p.y() + h / 2 + 5
    line = QgsGeometry.fromPolylineXY([
        QgsPointXY(xmin, ymin), QgsPointXY(xmin, ymax), 
        QgsPointXY(xmax, ymax), QgsPointXY(xmax, ymin),
        QgsPointXY(xmin, ymin)
    ])
    geom = pqt.convert_to_crs4326(line, "EPSG:3857")
    attr = ["Street"]
    # update features
    feat = QgsFeature()
    feat.setGeometry(geom)
    feat.setAttributes(attr)
    layer.dataProvider().addFeature(feat)
    layer.commitChanges()
    # export
    pqt.layer_to_shapefile(layer, os.path.join(fp_exp, "streets.shp"))


# ----------------------------------------------------------------------- #
# create terrain
def create_terrain(processing, pqt, fp_tif, fp_geo, p, buffer = 100):

    # set the path
    fp_exp = os.path.join(fp_geo, "terrain")
    fp_out = os.path.join(fp_exp, "dem.tif")
    if not os.path.exists(fp_exp):
        os.makedirs(fp_exp)
    
    # create the extent
    xmin, xmax = p.x() - buffer, p.x() + buffer
    ymin, ymax = p.y() - buffer, p.y() + buffer
    p_xy_min = QgsGeometry.fromPointXY(QgsPointXY(xmin, ymin))
    p_xy_max = QgsGeometry.fromPointXY(QgsPointXY(xmax, ymax))
    p_xy_min = pqt.convert_to_crs4326(p_xy_min, "EPSG:3857")
    p_xy_max = pqt.convert_to_crs4326(p_xy_max, "EPSG:3857")
    p1, p2 = p_xy_min.asPoint(), p_xy_max.asPoint()
    extent = "{:.9f},{:.9f},{:.9f},{:.9f} [EPSG:4326]".format(
        p1.x(), p2.x(), p1.y(), p2.y()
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
# create typology
def create_typology(fp_geo):

    # set the path
    fp_exp = os.path.join(fp_geo, "typology")
    fp_out = os.path.join(fp_exp, "typology.csv")
    if not os.path.exists(fp_exp):
        os.makedirs(fp_exp)
    
    # create the sheet
    data = [{
        "Name": "B00001",
        "STANDARD": "STANDARD7",
        "YEAR": 2015,
        "1ST_USE": "RESIDENTIAL",
        "1ST_USE_R": 1,
        "2ND_USE": "NONE",
        "2ND_USE_R": 0,
        "3RD_USE": "NONE",
        "3RD_USE_R": 0,
        "REFERENCE": "User - Input"
    }]

    # save the data
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = False)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    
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

    # import polygon simplification algorithms
    from cartagen import recursive_regression
    from shapely.wkt import loads

    # import pyqgistool module
    import pyqgistool as pqt

    # import pandas after QGIS initialization
    import pandas as pd

    # main function
    init_instance(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()