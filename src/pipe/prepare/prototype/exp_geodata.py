# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports geo-spatial inputs for the prototypes.
"""

import os
import sys
import configparser
import argparse
import math

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType
from tqdm import tqdm
from itertools import product


# ----------------------------------------------------------------------- #
# export geospatial inputs for the prototypes
def exp_geodata(config, args, processing, pqt):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "preparation", "prototype", city, "geometry")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_dem = os.path.join(fp_dir, "collection", "elevation", "terrain.tif")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_ctr = os.path.join(fp_dir, "preparation", "geopackage", "center.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # get the categories for the tasks
    category = {}
    for x in ["use_type", "construction_year"]:
        fp_csv = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp_csv, dtype = str)
        category[x] = sorted(list(set(df[city].values)))
        if "unknown" in category[x]:
            category[x].remove("unknown")
    ut_keys = category["use_type"]
    cy_keys = category["construction_year"]

    # construct geometry in local UTM meters, as used by CEA
    layer = QgsVectorLayer(fp_ctr, "center", "ogr")
    p, crs = get_projected_center(layer)

    # prototype buildings: [h (m), w (m), floors]
    buildings = {
        "PT1": [10, 20, 2], "PT2": [15, 30, 6], "PT3": [25, 30, 20]
    }

    # prepare terrain once for all prototypes in the city
    create_terrain(processing, fp_dem, fp_tmp, p, crs)

    # create the geometry inputs for the prototypes
    tasks = product(buildings, ut_keys, cy_keys, preferences)
    total = len(buildings) * len(ut_keys) * len(cy_keys) * len(preferences)
    for building, ut, cy, mode in tqdm(tasks, total = total):
        h, w, l = buildings[building]
        fp_geo = os.path.join(fp_tmp, building, f"{ut}_{cy}", mode)
        create_shapefile(pqt, fp_geo, fp_arc, p, crs, mode, ut, cy, h, w, l)


# ----------------------------------------------------------------------- #
# get the construction type
def get_construction_type(ut, cy):
    return ("RES" if ut == "residential" else "COM") + cy.removeprefix("S")


# ----------------------------------------------------------------------- #
# project the center point to local UTM
def get_projected_center(layer):
    """Return feature 1's point and its local, meter-based UTM CRS."""
    if not layer.isValid():
        raise ValueError("Invalid center layer.")
    if not layer.crs().isValid():
        raise ValueError("Invalid center layer CRS.")
    feature = layer.getFeature(1)
    geom = QgsGeometry(feature.geometry())
    if (not feature.isValid() or geom.isEmpty() or
            geom.type() != Qgis.GeometryType.Point or geom.isMultipart()):
        raise ValueError(
            "Center feature 1 must contain a non-empty single point."
        )

    wgs84 = QgsCoordinateReferenceSystem("EPSG:4326")
    try:
        geom.transform(QgsCoordinateTransform(
            layer.crs(), wgs84, QgsProject.instance()
        ))
        point = geom.asPoint()
        lon, lat = point.x(), point.y()
        if (not math.isfinite(lon) or not math.isfinite(lat) or
                not -180 <= lon <= 180 or not -80 <= lat <= 84):
            raise ValueError(
                "Center coordinates are outside the valid UTM range."
            )
        zone = min(60, int((lon + 180) // 6) + 1)
        epsg = (32600 if lat >= 0 else 32700) + zone
        crs = QgsCoordinateReferenceSystem(f"EPSG:{epsg}")
        if not crs.isValid():
            raise ValueError(f"Invalid local UTM CRS: EPSG:{epsg}.")
        point = QgsCoordinateTransform(
            wgs84, crs, QgsProject.instance()
        ).transform(point)
    except QgsCsException as error:
        raise ValueError(
            "Could not project the center point to local UTM."
        ) from error
    if not math.isfinite(point.x()) or not math.isfinite(point.y()):
        raise ValueError("Invalid projected center coordinates.")
    return point, crs


# ----------------------------------------------------------------------- #
# create shapefile
def create_shapefile(pqt, fp_geo, fp_arc, p, crs, mode, ut, cy, 
                     h = 20, w = 50, l = 4):
    """Align footprints and streets to true north in UTM; export in WGS84."""

    # set the path
    fp_exp = os.path.join(fp_geo, "building-geometry")
    fp_net = os.path.join(fp_geo, "networks")
    if os.path.isdir(fp_exp) and os.path.isdir(fp_net):
        return
    for f in [fp_exp, fp_net]:
        if not os.path.exists(f):
            os.makedirs(f)

    # Both the true-north bearing and geometry rotation are clockwise degrees.
    rotation = QgsBearingUtils.bearingTrueNorth(
        crs, QgsProject.instance().transformContext(), p
    )

    # create typology
    fp_dbs = os.path.join(fp_arc, mode, "ARCHETYPES")
    fp_use = os.path.join(fp_dbs, "USE", "USE_TYPES.csv")
    fp_con = os.path.join(fp_dbs, "CONSTRUCTION", "CONSTRUCTION_TYPES.csv")
    df_use = pd.read_csv(fp_use)
    df_con = pd.read_csv(fp_con).set_index("const_type")
    # map legacy year categories to residential / non-residential archetypes
    ct = get_construction_type(ut, cy)
    assert ut.upper() in df_use["use_type"].values, f"Unknown use type: {ut}"
    assert ct in df_con.index, f"Unknown construction type: {ct}"
    typology = {
        "year": int(df_con.loc[ct, "year_end"]),
        "const_type": ct,
        "use_type1": ut.upper(),
        "use_type1r": 1.0,
        "use_type2": "NONE",
        "use_type2r": 0.0,
        "use_type3": "NONE",
        "use_type3r": 0.0,
        "reference": "User - Input"
    }

    # create the zone geometry
    layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "floors_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "year", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "const_type", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type1", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type1r", type = QMetaType.Type.Double, len = 24, prec = 15),
        QgsField(name = "use_type2", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type2r", type = QMetaType.Type.Double, len = 24, prec = 15),
        QgsField(name = "use_type3", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type3r", type = QMetaType.Type.Double, len = 24, prec = 15),
        QgsField(name = "reference", type = QMetaType.Type.QString, len = 250),
    ])
    # set attribute and geometry
    xmin, xmax = p.x() - w / 2, p.x() + w / 2
    ymin, ymax = p.y() - h / 2, p.y() + h / 2
    rect = QgsGeometry.fromRect(QgsRectangle(xmin, ymin, xmax, ymax))
    rect.rotate(rotation, p)
    geom = pqt.convert_to_crs4326(rect, crs.authid())
    attr = ["B00001", int(l), 0, int(l) * 3, 0] + list(typology.values())
    # update features
    feat = QgsFeature()
    feat.setGeometry(geom)
    feat.setAttributes(attr)
    layer.dataProvider().addFeature(feat)
    layer.commitChanges()
    # export
    pqt.layer_to_shapefile(layer, os.path.join(fp_exp, "zone.shp"))

    # create the surroundings geometry
    layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "REFERENCE", type = QMetaType.Type.QString, len = 250),
    ])
    # place a 10 m square 25 m beyond the zone's true-north facade
    size, gap = 10, 25
    x, y = p.x(), p.y() + h / 2 + gap + size / 2
    xmin, xmax = x - size / 2, x + size / 2
    ymin, ymax = y - size / 2, y + size / 2
    rect = QgsGeometry.fromRect(QgsRectangle(xmin, ymin, xmax, ymax))
    rect.rotate(rotation, p)
    geom = pqt.convert_to_crs4326(rect, crs.authid())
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
    layer = QgsVectorLayer("LineString?crs=EPSG:4326", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "Id", type = QMetaType.Type.QString, len = 250),
    ])
    # set attribute and geometry
    xmin, xmax = p.x() - w / 2 - 5, p.x() + w / 2 + 5
    ymin, ymax = p.y() - h / 2 - 5, p.y() + h / 2 + 5
    line = QgsGeometry.fromPolylineXY([
        QgsPointXY(xmin, ymin), QgsPointXY(xmin, ymax),
        QgsPointXY(xmax, ymax), QgsPointXY(xmax, ymin),
        QgsPointXY(xmin, ymin)
    ])
    line.rotate(rotation, p)
    geom = pqt.convert_to_crs4326(line, crs.authid())
    attr = ["Street"]
    # update features
    feat = QgsFeature()
    feat.setGeometry(geom)
    feat.setAttributes(attr)
    layer.dataProvider().addFeature(feat)
    layer.commitChanges()
    # export
    pqt.layer_to_shapefile(layer, os.path.join(fp_net, "streets.shp"))


# ----------------------------------------------------------------------- #
# create terrain
def create_terrain(processing, fp_tif, fp_geo, p, crs, buffer = 100):
    """Clip a local UTM extent, preserving the DEM's CRS and pixel grid."""

    # set the path
    fp_exp = os.path.join(fp_geo, "topography")
    fp_out = os.path.join(fp_exp, "terrain.tif")
    if os.path.isdir(fp_exp):
        return
    if not os.path.exists(fp_exp):
        os.makedirs(fp_exp)

    # let Processing transform the full extent into the raster's CRS
    xmin, xmax = p.x() - buffer, p.x() + buffer
    ymin, ymax = p.y() - buffer, p.y() + buffer
    extent = QgsReferencedRectangle(
        QgsRectangle(xmin, ymin, xmax, ymax), crs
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
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["typical", "efficient", "excessive"],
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

        # import local module: pyqgistool
        import pyqgistool as pqt

        # import pandas after QGIS initialization
        import pandas as pd

        # main function
        exp_geodata(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
