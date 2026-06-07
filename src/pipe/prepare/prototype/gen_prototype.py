# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script generates prototypes for the project.
"""

import os
import configparser
import argparse
import shutil
import yaml

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType
from tqdm import tqdm
from itertools import product


# ----------------------------------------------------------------------- #
# generate prototypes for the project
def gen_prototype(config, args, processing, pqt):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_tif = os.path.join(fp_dir, "collection", "elevation", "terrain.tif")
    fp_ctr = os.path.join(fp_dir, "preparation", "geopackage", "center.gpkg")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_pro = os.path.join(fp_dir, "preparation", "prototype")
    for f in [fp_pro]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # get the categories for the tasks
    category = {}
    for x in ["use_type", "construction_year"]:
        fp = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp, dtype = str)
        category[x] = sorted(list(set(df[city].values)))
        if "unknown" in category[x]:
            category[x].remove("unknown")
    ut_keys = category["use_type"]
    cy_keys = category["construction_year"]

    # read the center points
    layer = QgsVectorLayer(fp_ctr, "center", "ogr")
    f = layer.getFeature(1)
    p = pqt.convert_to_crs3857(f.geometry(), "EPSG:4326")
    p = p.asPoint()

    # prototype buildings
    buildings = {
        "Type_1": [10, 25, 2],
        "Type_2": [20, 50, 4],
        "Type_3": [40, 100, 6],
    }

    # create the shapefile, terrain and typology for the prototype
    for building, (h, w, l) in tqdm(buildings.items()):
        for ut in tqdm(ut_keys, leave = False):
            for cy in cy_keys:
                fp_prj = os.path.join(fp_pro, building, f"{ut}_{cy}")
                for mode in preferences:
                    fp_geo = os.path.join(fp_prj, mode, "geodata")
                    os.makedirs(fp_geo, exist_ok = True)
                    create_shapefile(processing, pqt, fp_geo, p, h, w, l)
                    create_terrain(processing, pqt, fp_tif, fp_geo, p)
                    create_typology(fp_geo, ut, cy)
                    create_databases(fp_arc, fp_geo, mode)
                    create_yaml(fp_prj, fp_epw, mode)


# ----------------------------------------------------------------------- #
# create shapefile
def create_shapefile(processing, pqt, fp_geo, p, h = 20, w = 50, l = 4):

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
    attr = ["B00001", int(l), 0, int(l) * 3, 0, "User - Input"]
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
def create_typology(fp_geo, ut, cy):

    # set the path
    fp_exp = os.path.join(fp_geo, "typology")
    fp_out = os.path.join(fp_exp, "typology.csv")
    if not os.path.exists(fp_exp):
        os.makedirs(fp_exp)
    
    # create the sheet
    data = [{
        "Name": "B00001",
        "STANDARD": cy,
        "YEAR": 2005,
        "1ST_USE": ut.upper(),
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
# create databases
def create_databases(fp_arc, fp_geo, mode):
    # set the path
    fp_src = os.path.join(fp_arc, mode)
    fp_dst = os.path.join(fp_geo, "databases")
    if not os.path.exists(fp_dst):
        shutil.copytree(fp_src, fp_dst, copy_function = shutil.copyfile)


# ----------------------------------------------------------------------- #
# create yaml file
def create_yaml(fp_prj, fp_epw, mode):

    # set the path
    fp_shp = os.path.join(fp_prj, mode, "geodata", "shapefile")
    fp_ter = os.path.join(fp_prj, mode, "geodata", "terrain")
    fp_typ = os.path.join(fp_prj, mode, "geodata", "typology")
    fp_tec = os.path.join(fp_prj, mode, "geodata", "databases")
    fp_yml = os.path.join(fp_prj, mode, "workflow.yml")

    workflow = []
    # initialization
    workflow.append({
        "config": "default",
        "general:project": fp_prj,
        "general:scenario-name": mode,
    })
    workflow.append({
        "script": "dbf-to-csv-to-dbf",
        "parameters": {
            "input-file": os.path.join(fp_typ, "typology.csv"),
            "output-file-name": "typology.dbf",
            "output-path": fp_typ,
        }
    })
    workflow.append({
        "script": "create-new-scenario",
        "parameters": {
            "project": os.path.basename(fp_prj),
            "scenario": mode,
            "output-path": os.path.abspath(os.path.join(fp_prj, "..")),
            "zone": os.path.join(fp_shp, "zone.shp"),
            "terrain": os.path.join(fp_ter, "dem.tif"),
            "streets": os.path.join(fp_shp, "streets.shp"),
            "surroundings": os.path.join(fp_shp, "surroundings.shp"),
            "typology": os.path.join(fp_typ, "typology.dbf"),
        }
    })
    # weather-helper
    workflow.append({
        "script": "weather-helper",
        "parameters": {
            "weather": fp_epw
        }
    })
    # data initializer
    workflow.append({
        "script": "data-initializer",
        "parameters": {
            "databases-path": fp_tec,
        }
    })
    # archetypes-mapper
    workflow.append({
        "script": "archetypes-mapper",
        "parameters": {
            "input-databases": [
                "comfort", "architecture", "air-conditioning", 
                "internal-loads", "supply", "schedules"
            ],
        }
    })
    # radiation
    workflow.append({
        "script": "radiation",
        "parameters": {
            "multiprocessing": False,
        }
    })
    # schedule
    workflow.append({
        "script": "schedule-maker",
        "parameters": {
            "multiprocessing": False,
        }
    })
    # demand
    workflow.append({
        "script": "demand",
        "parameters": {
            "multiprocessing": False,
            "overheating-warning": False,
        }
    })

    # save yaml file
    with open(fp_yml, "w") as f:
        yaml.dump(workflow, f, sort_keys = False, width = 1000)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["baseline", "efficient", "wasteful"],
                        help = "operating modes")
    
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
    gen_prototype(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()