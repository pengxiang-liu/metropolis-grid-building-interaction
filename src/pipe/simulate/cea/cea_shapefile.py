# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the shapefile of the zone.
"""

import os
import re
import argparse
import configparser
import tempfile
import json
import numpy as np

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# create shapefile
def create_shapefile(config, args, processing, pqt):

    # get the arguments
    city, uid = args.city, args.uid
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dat = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_lyr, "complex.gpkg|layername=building_crs4326")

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

    # create shapefile
    create_zone(config, args, processing, pqt, f_uid)
    create_surroundings(config, args, processing, pqt, f_uid)
    create_streets(config, args, processing, pqt, f_uid)


# ----------------------------------------------------------------------- #
# create shapefile for zone
def create_zone(config, args, processing, pqt, f_uid):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash",
                          next(tempfile._get_candidate_names()))
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_jsn = os.path.join(fp_dir, "annotation", "parameter.json")
    fp_arc = os.path.join(fp_dir, "preparation", "architecture", mode)
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_dmp, "inputs", "building-geometry", "zone.shp")
    if not os.path.exists(fp_tmp):
        os.makedirs(fp_tmp)
    if not os.path.exists(os.path.dirname(fp_out)):
        os.makedirs(os.path.dirname(fp_out))
    
    # load the json file
    with open(fp_jsn, "r") as f:
        para = json.load(f)
    height = para[uid]["height"]
    cy = re.match(r'(.*) \((.*)\)', para[uid]["construction_year"]).groups()
    ut = re.match(r'(.*) \((.*)\)', para[uid]["use_type"]).groups()

    # map legacy year categories to CEA4 construction types
    ct = ("RES" if ut[0] == "residential" else "COM")
    ct += cy[0].removeprefix("S")
    fp_use = os.path.join(fp_arc, "ARCHETYPES", "USE", "USE_TYPES.csv")
    fp_con = os.path.join(fp_arc, "ARCHETYPES", "CONSTRUCTION",
                          "CONSTRUCTION_TYPES.csv")
    assert ut[0].upper() in pd.read_csv(fp_use)["use_type"].values, \
        f"Unknown use type: {ut[0]}"
    assert ct in pd.read_csv(fp_con)["const_type"].values, \
        f"Unknown construction type: {ct}"
    year = cy[1]

    # basement setting based on city
    match city:
        case _ if city in ["Chicago", "London", "Los_Angeles", "Melbourne", 
                           "New_York", "Paris", "Toronto"]:
            basement = 1  # one-story basement
        case _ if city in ["Beijing", "Shanghai", "Tokyo", "Hong_Kong", 
                           "Singapore"]:
            basement = 0  # no basement
        case _:
            raise ValueError(f"City {city} is not supported.")

    # create the complete attributes
    floors_ag = int(float(height) / 3)
    floors_bg = int(float(height) / 50 + basement)
    height_ag = int(float(height))
    height_bg = int((floors_bg + basement) * 3)
    attr = {
        "name": f_uid.attributeMap()["uid"],
        "floors_ag": floors_ag,
        "floors_bg": floors_bg,
        "height_ag": height_ag,
        "height_bg": height_bg,
        "reference": "User - Input",
        "year": int(year),
        "const_type": ct,
        "use_type1": ut[0].upper(),
        "use_type1r": 1.0,
        "use_type2": "NONE",
        "use_type2r": 0.0,
        "use_type3": "NONE",
        "use_type3r": 0.0,
    }

    # create layer
    layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "floors_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "reference", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "year", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "const_type", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type1", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type1r", type = QMetaType.Type.Double, len = 24, prec = 15),
        QgsField(name = "use_type2", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type2r", type = QMetaType.Type.Double, len = 24, prec = 15),
        QgsField(name = "use_type3", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "use_type3r", type = QMetaType.Type.Double, len = 24, prec = 15),
    ])
    # add features
    for f in [f_uid]:
        # add feature
        new_feat = QgsFeature()
        new_feat.setGeometry(f.geometry())
        new_feat.setAttributes(list(attr.values()))
        layer.dataProvider().addFeatures([new_feat])
    # commit changes
    layer.commitChanges()

    # export
    pqt.layer_to_shapefile(layer, fp_out)


# ----------------------------------------------------------------------- #
# create shapefile for surroundings
def create_surroundings(config, args, processing, pqt, f_uid):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    buffer = args.buffer
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", 
                          next(tempfile._get_candidate_names()))
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_fgd = os.path.join(fp_tmp, "foreground.gpkg")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_cpx = os.path.join(fp_lyr, "complex.gpkg|layername=building_crs4326")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_dmp, "inputs", "building-geometry",
                          "surroundings.shp")
    for f in [fp_fgd, fp_out]:
        if not os.path.exists(os.path.dirname(f)):
            os.makedirs(os.path.dirname(f))
    
    # get the clipped background
    layer_tmp = pqt.create_layer_from_features([f_uid])
    pqt.layer_to_geopackage(layer_tmp, fp_fgd)
    fp_clp = clip_on_buffered_extent(processing, fp_cpx, fp_fgd, fp_tmp, 
                                     buffer)
    
    # load the features of clipped buildings
    layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
    feats_clp = [i for i in layer_clp.getFeatures()]

    # load the layer of buildings
    layer_cpx = QgsVectorLayer(fp_cpx, "temporary", "ogr")

    # create the distance area object
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # get the surrounding buildings
    feats_sur = []
    for f_clp in feats_clp:
        attr, geom = f_clp.attributeMap(), f_clp.geometry()
        if attr["uid"] != args.uid:
            # retrieve the original feature
            f_cpx = layer_cpx.getFeature(attr["fid"])
            assert f_cpx.attributeMap()["uid"] == attr["uid"], "Error!"
            # check if the building is in the buffered range
            if not f_uid.geometry().intersects(f_cpx.geometry()):
                feats_sur.append(f_cpx)
    
    # create layer
    layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "REFERENCE", type = QMetaType.Type.QString, len = 250),
    ])
    # load the cleaned building heights
    df_bld = pd.read_csv(fp_bld, usecols = ["uid", "height"], index_col = "uid")
    heights = df_bld["height"].fillna(6)

    # get the surrounding buildings
    for f in feats_sur:
        attr, geom = f.attributeMap(), f.geometry()
        h = heights.loc[attr["uid"]]
        floors_ag = max(int(float(h) / 3), 1)
        height_ag = floors_ag * 3
        attr_new = [
            attr["uid"], floors_ag, height_ag, "User - Input"
        ]
        feat_new = QgsFeature()
        feat_new.setGeometry(geom)
        feat_new.setAttributes(attr_new)
        layer.dataProvider().addFeatures([feat_new])
    # create a fictitious building if no building is found
    if layer.featureCount() == 0:
        bbox = f_uid.geometry().boundingBox()
        x_min, y_min = bbox.xMinimum(), bbox.yMinimum()
        x_max, y_max = bbox.xMaximum(), bbox.yMaximum()
        x_new = (x_min + x_max) / 2
        y_new = y_max if y_min + y_max >= 0 else y_min
        anchor = qda.computeSpheroidProject(
            QgsPointXY(x_new, y_new), buffer, 0
        )
        square = [[
            qda.computeSpheroidProject(anchor, buffer * 0.2, i / 180 * np.pi)
            for i in [45, 135, 225, 315, 45]
        ]]
        feat_new = QgsFeature()
        feat_new.setGeometry(QgsGeometry.fromPolygonXY(square))
        feat_new.setAttributes(["Fictitious", 1, 3, "User - Input"])
        layer.dataProvider().addFeatures([feat_new])
    # commit changes
    layer.commitChanges()

    # export
    pqt.layer_to_shapefile(layer, fp_out)


# ----------------------------------------------------------------------- #
# create shapefile for streets
def create_streets(config, args, processing, pqt, f_uid):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    buffer = args.buffer
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", 
                          next(tempfile._get_candidate_names()))
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_fgd = os.path.join(fp_tmp, "foreground.gpkg")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_str = os.path.join(fp_lyr, "complex.gpkg|layername=road_crs4326")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_dmp, "inputs", "networks", "streets.shp")
    for f in [fp_fgd, fp_out]:
        if not os.path.exists(os.path.dirname(f)):
            os.makedirs(os.path.dirname(f))
    
    # get the clipped background
    layer_tmp = pqt.create_layer_from_features([f_uid])
    pqt.layer_to_geopackage(layer_tmp, fp_fgd)
    fp_clp = clip_on_buffered_extent(processing, fp_str, fp_fgd, fp_tmp, 
                                     buffer)
    
    # load the features of streets
    layer_str = QgsVectorLayer(fp_clp, "temporary", "ogr")
    feats_str = [i for i in layer_str.getFeatures()]

    # get the centroid of the zone
    pt_uid = f_uid.geometry().centroid().asPoint()

    # create the distance area object
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # create layer
    layer = QgsVectorLayer("LineString?crs=EPSG:4326", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "Id", type = QMetaType.Type.QString, len = 250),
    ])
    # get the streets from OSM
    for i, f in enumerate(feats_str, 1):
        geom = f.geometry()
        new_feat = QgsFeature()
        new_feat.setGeometry(geom)
        new_feat.setAttributes([f"S{i:05d}"])
        layer.dataProvider().addFeatures([new_feat])
    # create a fictitious street if no street is found
    if layer.featureCount() == 0:
        area = qda.measureArea(f_uid.geometry())
        coef = np.sqrt(area) * 2.5
        line = [[qda.computeSpheroidProject(pt_uid, coef, i / 180 * np.pi)
                 for i in [45, 135, 225, 315, 45]]]
        new_feat = QgsFeature()
        new_feat.setGeometry(QgsGeometry.fromMultiPolylineXY(line))
        new_feat.setAttributes(["S00000"])
        layer.dataProvider().addFeatures([new_feat])
    # commit changes
    layer.commitChanges()

    # export
    pqt.layer_to_shapefile(layer, fp_out)


# ----------------------------------------------------------------------- #
# clip on buffered extent
def clip_on_buffered_extent(processing, fp_bgd, fp_fgd, fp_tmp, buffer):

    # create buffered bounds in meters
    layer_fgd = QgsVectorLayer(fp_fgd, "foreground", "ogr")
    assert layer_fgd.isValid(), f"Invalid foreground: {fp_fgd}"
    crs = QgsCoordinateReferenceSystem("EPSG:3857")
    tr = QgsCoordinateTransform(layer_fgd.crs(), crs, QgsProject.instance())
    layer_buf = QgsVectorLayer("Polygon?crs=EPSG:3857", "temporary",
                               "memory")
    for f in layer_fgd.getFeatures():
        geom = f.geometry()
        geom.transform(tr)
        extent = geom.boundingBox()
        extent.grow(buffer)
        if extent.isEmpty():
            continue
        feat = QgsFeature()
        feat.setGeometry(QgsGeometry.fromRect(extent))
        layer_buf.dataProvider().addFeatures([feat])

    # clip the background
    fp_clp = os.path.join(fp_tmp, "clipped.gpkg")
    processing.run("native:clip", {
        "INPUT": fp_bgd,
        "OVERLAY": layer_buf,
        "OUTPUT": fp_clp
    })

    # return the clipped shapefile
    return fp_clp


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
    parser.add_argument("--buffer", type = int, default = 50,
                        help = "buffer")
    parser.add_argument("--terrain", action = "store_true",
                        help = "also create terrain with a 100-meter buffer")
    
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
        # import pyqgistool module
        import pyqgistool as pqt
        # import pandas after QGIS initialization
        import pandas as pd
        # main function
        create_shapefile(config, args, processing, pqt)
        if args.terrain:
            from cea_terrain import create_terrain
            terrain_args = argparse.Namespace(**vars(args))
            terrain_args.buffer = 100
            create_terrain(config, terrain_args, processing)
    finally:
        shutdown_qgis(qgis_app)
